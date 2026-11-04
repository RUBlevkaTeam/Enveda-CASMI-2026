"""Форк публичного E006 (canqiang/casmi26-e006-window-40-ice-fallback-true, LB 0.440 = наш ours0) + наши варианты,
каждый включается своим флагом (без флагов — копия E006):

--join-n N (j1, LB 0.398 при N 50 — отвергнут): PubChem join, см. ниже.
--pairtail: третий ранкер Engine 2 — LambdaRank на megayak sim_rank_rows_fppair.npz (imranarif536 «V44 PairTail»,
   код из shafiquatali/casmi26-pub-dreams), ранги смешиваются 0.85 / 0.15, топ-1 Engine 2 закреплён. Данные уже в E006.
--ours-gap-beta B: наш A4P (пайплайн notebooks/casmi26_submission.ipynb в отдельном процессе, как в
   prepare_kaggle_fusion.py) третьим голосом слияния по ключу метрики (вес B) — только у молекул без GLACIER и без
   конечных скоров ICEBERG, где у E006 нет различения изомеров (v7c там же ставит MetFrag-lite).

PubChem join (huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421, Apache-2.0, модуль pc_join.py): лучшие
N кандидатов PubChem-канала (структуры вне пула) входят в набор кандидатов движка v1 и получают все его признаки и место
от его ранкера, а не только фиксированные слоты 2/4/6/8/10 или 4/8/12/16/20. На базе v4n 0.409 → 0.420.

Публичные ноутбуки в репозиторий не кладутся: скрипт берёт скачанные копии (`kaggle kernels pull … -m`) и меняет в E006:
1. ячейку PubChem-канала — глубина списка CASMI_PC_K (K = 25 в probe_core2 → из окружения); первые 25 (всё, что видит
   остальной E006: слоты, правило продвижения, вход ICEBERG/GLACIER, хвост) не меняются, глубокий список — PC_DEEP;
2. ячейку движка v1 — pc_join.install(E, V, 'first');
3. ячейку базовых списков — инъекция первых N из PC_DEEP перед V.run, если lib_max < PC_JOIN_MAX_LIB (на коммите —
   без ворот, чтобы код прошёл на всех 12 молекулах); в BASE у вставленных строк — исходный SMILES PubChem.
   Вставленные строки идут с pid −1, как продукты генератора: популярность пула их не двигает, группа формулы '|gen'
   (так же в оригинальном join).
Слияние PubChem по слотам дальше видит те же 25 структур и пропускает уже попавшие в список (merge сравнивает ключи).

  python scripts/prepare_kaggle_e006.py --user kratosyan --src <E006 .ipynb> --src-meta <его kernel-metadata.json> \
      --join-src <ноутбук huseyinemreaksoy .ipynb> --join-n 50 --join-max-lib 0.7
  python scripts/prepare_kaggle_e006.py ... --pairtail --slug casmi26-e006-pairtail --out e006_pairtail_kernel
  python scripts/prepare_kaggle_e006.py ... --ours-gap-beta 1.0 --slug casmi26-e006-oursgap --out e006_oursgap_kernel
  kaggle kernels push -p artifacts/kaggle/<out> --accelerator NvidiaTeslaT4

Чистая сборка (docs/compliance-2026-10-15.md: WP0, WP3, WP5, WP10) — только веса с кодом обучения и разрешённые данные:
--clean: allowlist датасетов (CLEAN_ALLOWED; всё остальное — ошибка сборки), отключены CLEAN_DROP (Engine 1 и
   FPNet A+B ahmedberatozer, FPNet и строки pv-ранкера prvsiyan, DreaMS hengck23, колесо eveliaveldrine, zoli800),
   PubChem-канал выключен (до --pc-ours), хвост DreaMS удалён, атрибуция всех источников — в первой ячейке.
   Требует --no-e1 (или --e1-own) и --e2-nofp (или --e2-own-fp); несовместим с --join-n, --zoli-gap-beta и --pairtail
   (с --e2-own-fp PairTail законен: его строки — наши).
--no-e1 (WP5): ячейки Engine 1 (v4n) заменены: локальный chem (ключ метрики, нейтральная масса) и BASE из нашего A4P
   (--base-src ours, по умолчанию) или RRF(OURS 1.0, ENG 0.6) (--base-src rrf) в формате (smis, keys, lib_max, scores,
   forms); lib_max — из выгрузки ours_runner (cos_max), POOLPOP выключен; ячейка ICE без `del V, E, bank` (вход ICE, как
   в E006, = BASE ∪ ENG ∪ PC); итоговый run_manifest без MANIFEST v4b.
   'ours' устроен как E006 (первый список — OURS вместо v4n, ENG вливается один раз с ALPHA 0.6 в яч. 26/30/33).
   'rrf' считает ENG дважды: внутри BASE (0.6) и снова в яч. 26/30/33 — при расхождении списков топ-1 ENG обгоняет топ-1
   OURS (1/(3+4) + 0.6/4 = 0.293 против 0.25), хотя ENG без FP слабее A4P (0.272 против 0.313); только для сравнения.
--e2-nofp (WP3): Engine 2 без FP-моделей prvsiyan и без pv-ранкера (rank_train.npz): только nofp-ранкер megayak,
   PairTail выключен, датасеты casmi26-fp-models-v2 / casmi26-ranker-features отключены, хвост DreaMS удалён.
--pc-ours (WP4): ячейка PubChem-канала — наш раннер (scripts/pc_channel_runner.py + casmi/pubchem_channel.py, встроены
   литералами) на нашей FPNet (fpnet_f* из casmi-artifacts) в своём процессе, выход тот же pc_lists.json; отключены
   casmi26-v3-models и casmi26-pubchem-tier (хранилище — зеркало в датасете dmitriigluzdov). Слияние E006 прежнее, кроме
   порогов в единицах f·z: REL_TH и продвижение rel > PC_REL_PROMO — константы ячейки канала: из калибровки --pc-calib
   (casmi.pubchem_channel calibrate на псевдотесте), из --pc-rel-th / --pc-rel или предварительные PC_OURS_REL_TH /
   PC_OURS_REL_PROMO (c10: 600 / 150 в сырых единицах нашей FPNet — до калибровки). --pc-taut-top N — раннеру.
   Работает и без --clean (тогда из яч. настройки убираются только пути v3).
Шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8; оба флага по умолчанию выключены, разрешены и с --clean):
--gl-covered-only final: в финальном слиянии (ячейка оверлея metric_identity_fusion и rerank_row E005–E007 — оба места,
   иначе восстановление контроля E004 в rerank_row падает) перестановка групп одной формулы по GLACIER и запасному
   ICEBERG двигает только членов со скором симулятора, между их слотами (_rerank_covered — своя ячейка перед оверлеем;
   при полном покрытии ≡ gl_fuse.rerank_multi). 'all' (ещё перестановки уровня BASE) не реализован.
--fill-empty-ours: строка без Engine 2 и без настоящих кандидатов (только 'CCO') при непустом OURS[mid] получает
   OURS[mid][:25] — в ветке no_engine rerank_row (только вариант) и последней ячейкой (после rank2);
   аудит fill_ours_rows.
--pc-e1 [S0_KERNEL S1_KERNEL] (план B WP4): PubChem-канал E006 без изменений (его ячейка, pc_runner, probe_core2, V17_PATCH,
   пороги REL_TH 600 и rel 250 / --pc-rel) на нашей паре FPNet той же архитектуры: ячейка PC-E1 перед ним задаёт V3MOD —
   ровно две ссылки fpnet_0.pt → S0/fpnet_S0.pt (выход первого кернела, по умолчанию casmi-e1fpnet-hs0) и fpnet_1.pt →
   S1/fpnet_S1.pt (второго, casmi-e1fpnet-s1) — и V3CODE — пакет casmi из ссылок на fpnet / chem / spectra нашего MIT-порта
   (kratosyan/casmi-e1fpnet-code, casmi/e1); громкие assert (вне try). casmi26-v3-models отключён в любой сборке, хранилище
   PubChem — как в E006 (данные). Работает с --clean и --no-e1 (BASE: формат (smis, keys, lib_max) даёт ячейка ICE, как
   с --pc-ours); несовместим с --pc-ours и --join-n.
--bio-src prvsiyan|sergiomalv|none: ChEBI / LIPID MAPS пула Engine 2 (docs/public-notebooks-2026-10-16.md, п. 1): датасет
   заменяется на месте в списке из src_meta (оба сразу — никогда: find() берёт самый короткий путь); sergiomalv — ещё
   ячейка проверки имён файлов перед Engine 2, none — блок BIO в casmi_engine.py убран. Без флага — prvsiyan, как было;
   с --clean явно — только sergiomalv или none.
--robust: PYTHONHASHSEED=0 первой ячейкой кода (подпроцессы воспроизводимы), ячейка rank2 в try/except (сбой — выход
   E006, как E2R2 omerfarukmerey; коммит после этого падает), max(set(adducts), key=adducts.count) → max(adducts, …) во
   встроенном коде, если такое есть (в E006 — нет).
--e1-own [S0_KERNEL RANK_KERNEL] (WP7): Engine 1 возвращается как E1-lite на наших весах (по умолчанию casmi-e1fpnet-hs0
   casmi-e1rank): код движка — наш MIT-порт (kratosyan/casmi-e1fpnet-code, casmi/e1; ячейка E1-OWN перед ячейкой кода
   движка строит из ссылок на его модули пакет E1CODE/casmi/e1, ячейки движка импортируют casmi.e1.*), банк FPNet —
   ровно S0/fpnet_S0.pt выхода первого кернела, ранкер — ranker_e1lite.pkl второго (формат ranker_v4b.pkl, тот же
   rank_score); без V1FE, семейств fe_v4, fe_A/B/D, fragnet и приоров derivation. Правки E006 — по шапке
   src/casmi/e1/rank.py: BASE — Engine.run + rank_score(X, FEATURES), POOLPOP прежний (данные dmitriigluzdov), ячейка
   ICE — del E, bank, run_manifest — families=[] + E1_OWN_INFO (sha256 моделей и модулей порта). Громкие assert (вне
   try): веса Engine 1 ahmedberatozer во входах, нет файла или их два, не ранкер E1-lite, casmi не из порта, во входах E1
   — имена, которые find() ищет по всем датасетам. С --robust engine.py порта — копия с max(adducts, …) вместо
   max(set(adducts), …) (движок работает в ядре, его хеш-сид PYTHONHASHSEED=0 не задаёт; прочие модули — ссылки).
   check_e1_own (любая сборка с флагом) — по AST: имён V / MAN /
   v1engine / V4CODE / V4MOD нет, casmi — только casmi.e1.*, банк — один ModelBank([_s0]). Несовместим с --no-e1,
   --base-src и --join-n; с --clean, --pc-e1, --e2-nofp, --bio-src, --robust, --e2rank2, шагом 0 — да. Без --clean из
   ячейки настройки убираются только пути v4b и проверка MANIFEST, датасеты v4b и fpnet-full1 отключаются.
--e1-bank S0[,S1][,H] (m5, только с --e1-own): банк FPNet E1-lite — несколько НАШИХ моделей, ModelBank порта усредняет их
   сырые логиты: S0 (S0/fpnet_S0.pt) и H (H/holdout_H.pt) — выход кернела слота S0 (casmi-e1fpnet-hs0), S1
   (S1/fpnet_S1.pt) — второй кернел --pc-e1 (casmi-e1fpnet-s1). Ячейка E1-OWN находит каждую модель (ровно один файл,
   sha256 в E1_OWN_INFO['bank'], find-имена и в кернелах банка), ячейка движка — ModelBank(_bank): пути — только из
   наших кернелов, nbits каждой модели = пул, замер цены банка (FPNet-часть Engine.run ×N, печать и
   E1_OWN_INFO['bank_timing']), средний |z| каждой модели и их среднего (bank_timing['mean_abs_logit']) и пометка о
   моделях без BCE (S1: --w-bce 0, её логиты не привязаны к вероятностям и могут перевесить в среднем; ранкер E1-lite
   обучен на строках банка из одной H — банк проверять отдельным вариантом m5b и его псевдо, а не вместе с другой
   правкой); check_e1_own — один ModelBank(_bank) и _bank только оттуда. Кернел S1 добавляется в kernel_sources, если
   его нет. 'S0' / без флага — побайтно прежнее.
--e1-rank-kernel KERNEL [FILE] (только с --e1-own): ранкер E1-lite из выхода другого нашего кернела (по умолчанию
   casmi-e1rank / ranker_e1lite.pkl; casmi-e1rank-sweep — ranker_e1lite_v2.pkl, иначе FILE обязателен); ячейка E1-OWN
   ищет ровно один файл с этим путём (assert), проверки формата ранкера (kind e1lite, 94 признака) — прежние.
   Описание раздела 5 называет кернелы --e1-own (и --e1-rank-kernel) как есть: со слагами по умолчанию текст прежний,
   с другими (--e1-own foo-s0 foo-rank) раньше в нём оставались casmi-e1fpnet-hs0 / casmi-e1rank.
--e2-depth N (m5): max_depth HGB-ранкеров Engine 2 в литералах ENG_FILES (casmi_engine.py RANK.GBM — nofp-ранкер, pv.py
   CFG.GBM — pv-ранкер) 6 → N (dmitriigluzdov/casmi-26-from-spectra-to-structures v51: 7); eng_runner — assert до
   E.main и печать в конце; источник — в заметке и в блоке Attribution. Без флага — побайтно E006.
--e2-own-fp [FP_KERNEL ROWS_KERNEL] (WP8, m6; по умолчанию casmi-pvfp-train casmi-e2rows-lib): Engine 2 на НАШИХ FPNet и
   строках ранкеров по плану шапки src/casmi/e2rows.py (шаги 1–6). FPNet — fp_single_ours.pt + fp_merged_ours.pt выхода
   FP_KERNEL (у кернела полного расписания casmi-pvfp-long* — fp_*_long.pt; '<owner>/<слаг>' — кернел сокомандника,
   законный и в чистой сборке, если владелец из E2OWN_TEAM, иначе ошибка parse_args / check_clean; holdout-кернелы
   *-hold<K> — ошибка), merged — по «merged» в имени (как load_fp_models);
   строки — выход ROWS_KERNEL: pv-ранкер обучается в рантайме на rank_train_ours.npz (вместо E.find('rank_train.npz')),
   nofp-ранкер — на sim_rank_rows_nofp_ours.npz (вместо файла megayak), PairTail (--pairtail; в чистой сборке — только с
   этим флагом) — на e2_pair_rows_ours.npz. FP-колонки строк посчитаны holdout-FPNet: семейство рантайма (ours / long)
   обязано совпасть — parse_args по E2OWN_ROWS_FAMILY (casmi-e2rows-lib — casmi-pvfp-hold0, т. е. с casmi-pvfp-long
   нельзя), ячейка — по e2rows_inputs.json. Ячейка E2-OWN-FP перед Engine 2: выход кернела — по '<owner>/<слаг>' в пути
   (без владельца — только единственный каталог со слагом), каждый файл — ровно один в выходе своего кернела, в выходах —
   только файлы allowlist (e2own_allowed: свои FPNet / логи / сводка / interim / wandb, три файла строк и справка сборки,
   служебные файлы Kaggle), формат строк (массивы, ширина X, блоки) — по заголовкам npz, у каждого шарда строк — пара
   holdout-FPNet того же семейства, датасетов и файлов prvsiyan / megayak во входах нет, find-имён в наших выходах нет
   (громкие assert вне try); пути — JSON (CASMI_E2_OWN_FP), раннер берёт их оттуда;
   движок — _ours_rows (assert на имя) на каждом fit_*, после load_fp_models — ровно single + merged с битами пула;
   с --pairtail — ворота в конце ячейки Engine 2 вне try (печать ворот раннера ровно одна, top1_locked_pair_tail > 0);
   run_manifest — E2_OWN_FP_INFO (sha256, формы, семейство, holdout-FPNet строк, сводки pvfp / e2rows). Датасеты prvsiyan
   fp-models-v2 / ranker-features и megayak casmi26-simulated-ranker-rows отключены (и без --clean); check_clean — без
   строк megayak (allowlist, E2OWN_FORBIDDEN) + check_e2_own_fp (любая сборка с флагом). Несовместим с --e2-nofp.
Без новых флагов сборка побайтно прежняя (c4/c10 — tests/test_prepare_e006.py).
Офлайн-бенчмарк (docs/benchmark-plan.md, BM2 + ядро BM3; контракты K1–K3 там же):
--bench KERNEL ('<owner>/<слаг>' или слаг; только с --clean, не с --pseudo и --pc-ours; модели — не видевшие структур
   бенчмарка: с --e1-own / --pc-e1 — только с --holdout-models, не с --e1-bank, с --e2-nofp — только с --e2-nofp-ours):
   прогон на бенчмарке из структур train — выходе CPU-кернела KERNEL (scripts/prepare_kaggle_bench.py: bench_test.parquet,
   bench_sample_submission.csv, bench_drop.json, bench_mask.json, bench_info.json; ответы bench_answers.csv ноутбук не
   читает). Машинерия PSEUDO (COMP → /kaggle/working/pseudo_comp, PSEUDO_PRE, PSEUDO_ENG_FILL, дамп), но train.parquet —
   отфильтрованная копия (поток row group'ов pyarrow в /tmp; строка уходит, если её inchikey14 в drop['all'] или
   (ingest_lib, inchikey14) в drop['by_lib']; assert по копии с диска: ни одной такой не осталось; счётчики удаления —
   как у кернела бенчмарка, проверившего его по ключу метрики), а маски bench_mask.json (c2b — вне всех пулов, кроме
   PubChem; c3 — вне всех; необязательная v2 — вне производных пула v2) — в каждом движке: Engine 1 (окна пула v2 без
   строк c2b ∪ c3 ∪ v2, как DropPool casmi.e1.sim), PubChem-канал E006 (pool_keys: c2b и v2 — из пула, c3 — в
   исключения; best_pool_fz — без строк c2b ∪ c3 ∪ v2), Engine 2 (пул без c2b ∪ c3 и они же сняты с выхода раннера),
   OURS (COCONUT без c2b ∪ c3, литслой PubChem — без c3). Подпроцессам маска — файлом (CASMI_BENCH_MASK), каждая правка
   встроенного кода — по якорю (ровно одно вхождение). Бюджеты ICE / GLACIER — × (молекул бенчмарка / BENCH_REF_MOLS):
   покрыта та же доля молекул, что на скрытом тесте. Сразу после каждого движка-подпроцесса — BENCH-HEALTH (assert:
   движок отработал — список у доли ≥ BENCH_MIN_LISTS молекул, отчёт раннера о маске; сбой подпроцесса ячейки движков
   глотают). Ячейка контроля после BASE: кандидаты движков с маскированным ключом — assert 0 (сгенерированные Engine 1 —
   только печать), снимок ключей хвоста BASE и сгенерированных — в дамп (base_tail_keys / base_gen).
--holdout-models (только с --e1-own и --pc-e1, не с --e1-bank): банк Engine 1 — только H (H/holdout_H.pt выхода
   первого кернела --e1-own: без фолда 0 и наших сплитов), PubChem-канал — H в обоих слотах (первый кернел --pc-e1; раннер
   ждёт ровно два fpnet_*.pt — среднее двух копий есть H; assert «разные sha256» — только под этим флагом наоборот).
--e2-nofp-ours [KERNEL] (только с --e2-nofp; по умолчанию casmi-e2rows-long): nofp-ранкер Engine 2 обучается на наших
   строках sim_rank_rows_nofp_ours.npz выхода KERNEL (ячейка E2-NOFP-OURS: ровно один файл, формат по заголовкам npz,
   путь — CASMI_E2_NOFP_OURS) вместо строк megayak (в их запросах — все структуры npx); датасет megayak отключён.
--e2-banks [KERNEL] (только с --e2-nofp и --e2-nofp-ours; по умолчанию casmi-e2banks; решение организаторов 22.10 —
   docs/compliance-2026-10-23.md): банки кандидатов Engine 2 — выход нашего кернела KERNEL (scripts/prepare_kaggle_banks.py
   → scripts/build_e2_banks.py: COCONUT 2026-09, ChEBI rel255, LIPID MAPS LMSD; coco_* + fp_bits.npy + bio_* +
   e2banks_manifest.json) вместо prvsiyan/coconut-casmi26-candidates и ChEBI / LIPID MAPS prvsiyan / sergiomalv (все три
   датасета отключаются, и без --clean). Код Engine 2 не меняется (find() движка и подмена fp_bits в eng_runner);
   ячейка E2-BANKS перед Engine 2 (после E2-NOFP-OURS; громкие assert вне try): сторонних банков во входах нет, каждый
   файл банков — один и в выходе KERNEL (fp_bits.npy может быть ещё в v2-pool), sha256 = манифесту, ширина 6 930 бит,
   find-имён в выходе банков нет, строки nofp посчитаны на тех же банках (e2rows_banks.json кернела строк: banks_key —
   scripts/e2banks_key.py, sha256 файлов банков и nbits, без изменчивых полей манифеста; справка без banks_key — отказ;
   e2rows_inputs.json: ширина и n_bio пула шардов = банку); run_manifest — E2_BANKS_INFO (banks_key; sha256 манифеста —
   для сведения). Строки nofp — только на наших банках (prepare_kaggle_e2rows.py --banks, casmi-e2rows-ob; allowlist
   e2banks_rows_error при сборке: BANKS в run.py локальной папки кернела строк = KERNEL, без папки — слаг *-ob;
   casmi-e2rows / -lib / -long / -dev — отказ); несовместим с --bio-src и --bench (маски бенчмарка — по банкам
   prvsiyan / sergiomalv, R9). check_e2_banks (любая сборка с флагом) + allowlist --clean без трёх датасетов.
--dump-keys offline|kernel (с --pseudo / --bench; по умолчанию offline): ключи SMILES дампа. Дамп (K3) — pseudo_dump.json
   (списки до rank2, pc_raw, eng_keys, base_keys, ours_conf, ice_meta / gl_meta, meta, исходники ячеек слияния),
   pseudo_dump_final.json (последней ячейкой — после rank2 и FILL: итоговый сабмит и rank2_applied — дошла ли ячейка
   rank2 до конца) и pseudo_dump_run.json (прогон целиком: у шардов разное, а в дампе — только поля по молекулам и
   общие). 'offline' — в ядре только даровые ключи
   (pc_keys, ключи Engine 2, ключ метрики, уже посчитанный финальным проходом), прочие — scripts/pseudo_keys.py.
   Сборки --pseudo меняются только этим дампом (их эталоны в тестах пересчитаны намеренно).
--n1a [IPYNB] (N1A, docs/public-notebooks-2026-10-23.md §2, §5 п. 1): молекулы без настоящего [M+H]+ получают скоры
   GLACIER по своим [M+NH4]+ / [M-H2O+H]+, пересчитанным в прокси [M+H]+ (seyitkaangunes — автор; блок яч. 21
   ahmedberatozer/casmi26-v15-n1a = яч. 29 seyit). Блок «# ---- N1A_MCE … /N1A_MCE» и лог PubChem — из скачанного .ipynb
   (по умолчанию artifacts/kaggle/n1_src/v15/casmi26-v15-n1a.ipynb; в git не класть; только разбор JSON), sha256 обоих —
   N1A_BLOCK_SHA256 / N1A_PCLOG_SHA256, остаток ячейки — побайтно наша ячейка ICE/GLACIER E006 (иначе ошибка сборки);
   вставка — в ту же ячейку после try GLACIER и перед печатью GL rerank stats. Правки блока: N1-SOFT (без raise на коммите:
   любой сбой N1 — только лог, молекулы без прокси на этом прогоне; assert'ы коммита на скоринге не исполняются, так что
   «N1 FAILED» коммита не выключает N1 на скрытом тесте), N1-LOG (строка «N1A: … | verdict OK|DEGRADED|FAILED», N1_REPORT
   → run_manifest.json; OK = «N1 OK», драйвер ok и на коммите упражнение стража оставило > 0), с --ours-gap-beta —
   N1-GAP-GUARD (прокси-GL только у N1-молекул с конечным ICE где-либо в словаре: фильтр до драйвера, страховка после;
   прочие остаются в ветке ours_gap). В финале N1-строка без конечного ICE в окне 40 снимает прокси и идёт веткой c12 / m12,
   но её список PubChem и слияние яч. 19 прокси уже видели (как у v22) — сама строка может отличаться от c12 / m12.
   Входов Kaggle не добавляет (casmi26-glacier, casmi26-iceberg уже есть). Несовместим с --pseudo, --bench,
   --zoli-gap-beta, --ours-nogl-beta; с --ours-gap-beta — только вместе с --n1-joint.
--n1-joint (только с --n1a): N1-челленджер flexonafft (casmi26-closing-the-evidence-gap v47) по
   ahmedberatozer/casmi26-v22-n1-challenger: N1_COMPLEMENT = False, в rerank_row варианта (ice_fallback=True) N1-строки
   переставляются по [ice, gl] (контроль E004 — прежний [{}, gl]); с --gl-covered-only — gl_fuse.rerank_multi([ice, gl])
   только у N1-строк варианта, прочие — _rerank_covered. Несовместим с --msnet-lam.
--n1-budget S (только с --n1a): бюджет драйвера N1 на скоринге, 60…3600 с (v15: 1200; коммит — 600; подпроцесс
   убивается через бюджет + 600 с).
--pc-cand-gate (гейт pc465, docs/public-notebooks-2026-10-24.md §2.1, §6 п. 1; sanpier/pubchem-neural025-lb-0-466 V2, run
   361467701; dmitriigluzdov V26): продвижение PubChem на 1-е место — по доказательствам лидера списка после ICE/GL, а не
   лидера канала: probe_one (V17_PATCH) хранит promotion_evidence[ключ] = {smiles, raw_fz, S, pop}, раннер кладёт его в
   pc_lists.json (строки V2 дословно), слияние — (S > S_TAU и pop ≥ POP_TAU) или raw_fz − best_pool_fz > порога rel
   старого гейта (E006 250 / --pc-rel); слоты — по rel канала. Без доказательств / не тот SMILES / нечисловые — у молекулы
   старый гейт (hailonglv), счёт откатов и изменённых решений — строка «PC-CAND-GATE: eligible …», PC_CAND_GATE в
   run_manifest, pubchem_promotion_audit.csv; строка «PC-CAND-GATE: lists with leader evidence N of M» — по всем спискам
   после ICE/GL (на коммите все молекулы untouched, ожидается 12 of 12). Входы канала у V2 другие (fold0, объединение
   хранилищ, бонусы pop, POP_LAM 0.15): эффект +0.001 к нам не переносится. Старый pc_lists.json удаляется до раннера;
   ненулевой код выхода раннера — только лог (у V2 rr.check_returncode(): канал выключился бы и при падении на выходе
   после записи файла). Только канал E006 (c-линия, --pc-e1: тот же код канала, гейт уже в его единицах); --pc-ours,
   --clean без --pc-e1, --join-n, --pseudo / --bench — отказ.

--ours-kernel K: модель --ours-model берётся из выхода кернела K (этап обучения): в ours_input подключается только его
   папка models/ (в results/ — одноимённый файл оценки, find нашего ноутбука взял бы первое совпадение).

  python scripts/prepare_kaggle_e006.py ... --clean --no-e1 --e2-nofp --ours-gap-beta 1.0 --base-src ours \\
      --ours-model A4R --ours-kernel casmi-train-a4ptrain --slug casmi26-clean-min0 --out clean_min0_kernel
  python scripts/prepare_kaggle_e006.py ... --clean --no-e1 --e2-nofp --pc-ours --ours-gap-beta 1.0 --base-src rrf \\
      --slug casmi26-clean-min1 --out clean_min1_kernel [--pc-calib pc_calib.json]
  python scripts/prepare_kaggle_e006.py ... <флаги clean_min0> --e2rank2 --gl-covered-only final --fill-empty-ours \\
      --slug casmi26-clean-m2 --out clean_m2_kernel                        # Ч-мин + шаг 0 (контроль: без двух флагов)
  python scripts/prepare_kaggle_e006.py ... <флаги clean_min0> --e2rank2 --pc-e1 casmi-e1fpnet-hs0 casmi-e1fpnet-s1 \\
      --bio-src sergiomalv --robust --pc-rel 150 --slug casmi26-clean-m3 --out clean_m3_kernel   # m1 + PubChem план B
  python scripts/prepare_kaggle_e006.py ... --clean --e1-own --e2-nofp --ours-gap-beta 1.0 --ours-model A4R \\
      --ours-kernel casmi-train-a4ptrain --e2rank2 --pc-e1 casmi-e1fpnet-hs0 casmi-e1fpnet-s1 --bio-src sergiomalv \\
      --robust --pc-rel 150 --gl-covered-only final --slug casmi26-clean-m4 --out clean_m4_kernel   # m3 + E1-lite + L0
      [--pseudo kratosyan/casmi-pseudo --slug casmi26-clean-m4-pseudo --out clean_m4_pseudo]
  python scripts/prepare_kaggle_e006.py ... <флаги m4> --e2-depth 7 \\
      --slug casmi26-clean-m5a --out clean_m5a_kernel                   # m4 + только глубина 7 у E2 (первым на LB)
      [--pseudo kratosyan/casmi-pseudo --slug casmi26-clean-m5a-pseudo --out clean_m5a_pseudo]   # база ворот m6 (ENG)
  python scripts/prepare_kaggle_e006.py ... <флаги m4> --e1-bank S0,S1,H \\
      --slug casmi26-clean-m5b --out clean_m5b_kernel                   # m4 + только банк E1 S0+S1+H
      [--pseudo kratosyan/casmi-pseudo --slug casmi26-clean-m5b-pseudo --out clean_m5b_pseudo]   # ворота банка: против
                                                                        # m4-pseudo (BASE MRR / recall@60)
  python scripts/prepare_kaggle_e006.py ... <флаги m4> --e1-bank S0,S1,H --e2-depth 7 \\
      --slug casmi26-clean-m5 --out clean_m5_kernel                     # m4 + оба (только после m5a и m5b)
      [--pseudo kratosyan/casmi-pseudo --slug casmi26-clean-m5-pseudo --out clean_m5_pseudo]
  python scripts/prepare_kaggle_e006.py ... <флаги m5a, --e2-nofp → --e2-own-fp> --pairtail \\
      --slug casmi26-clean-m6 --out clean_m6_kernel                     # m5a + Engine 2 на наших FPNet и строках (WP8)
      [--pseudo kratosyan/casmi-pseudo --slug casmi26-clean-m6-pseudo --out clean_m6_pseudo]   # ворота: против m5a-pseudo
  python scripts/prepare_kaggle_e006.py ... <флаги m5a, --e2-nofp → --e2-own-fp> \\
      --slug casmi26-clean-m6a --out clean_m6a_kernel                   # m6 без PairTail (вклад PairTail — m6 − m6a)
  python scripts/prepare_kaggle_e006.py ... <флаги m7> --bench kratosyan/casmi-bench --holdout-models \\
      --e2-nofp-ours casmi-e2rows-long --slug casmi26-clean-m7-bench --out clean_m7_bench   # m7-H на бенчмарке (BM6)
  python scripts/prepare_kaggle_e006.py ... <флаги m7 без --bio-src sergiomalv> --e2-nofp-ours casmi-e2rows-ob \\
      --e2-banks casmi-e2banks --slug casmi26-clean-m12 --out clean_m12_kernel   # m11 на наших банках Engine 2
  python scripts/prepare_kaggle_e006.py ... --e2-nofp --e2-nofp-ours casmi-e2rows-long --ours-gap-beta 1.0 --e2rank2 \\
      --pc-rel 150 --bio-src sergiomalv --robust --drop-unused --slug casmi26-e006-c11 --out e006_c11_kernel
                                                                        # c10 без megayak / PairTail / FP prvsiyan
  python scripts/prepare_kaggle_e006.py ... --e2-nofp --e2-nofp-ours casmi-e2rows-ob --ours-gap-beta 1.0 --pc-rel 150 \\
      --e2rank2 --robust --e2-banks --drop-unused --slug casmi26-e006-c12 --out e006_c12_kernel   # c11 на наших банках
  python scripts/prepare_kaggle_e006.py ... <флаги c12> --n1a --n1-joint --slug casmi26-e006-c13 \\
      --out e006_c13_kernel                                             # c12 + N1A + N1-челленджер
  python scripts/prepare_kaggle_e006.py ... <флаги m12> --n1a --n1-joint --slug casmi26-clean-m13 \\
      --out clean_m13_kernel                                            # m12 + N1A + N1-челленджер
  python scripts/prepare_kaggle_e006.py ... <флаги c12> --e2-nofp-bal --n1a --n1-joint --pc-cand-gate \\
      --slug casmi26-e006-c15 --out e006_c15_kernel                     # c14 + N1A + челленджер + гейт pc465
  python scripts/prepare_kaggle_e006.py ... <флаги c12> --n1a --n1-joint --pc-cand-gate --own-gl --own-ice \\
      --pin-ahmed-sha --slug casmi26-e006-c16i --out e006_c16i_kernel   # c16h + свой ICE + пины sha всех файлов ahmed
  python scripts/prepare_kaggle_e006.py ... <флаги c19> --v4b-own --slug casmi26-e006-c21 --out e006_c21_kernel
                                                                        # c19 + D' и R1 нашего кернела casmi-c12r-v4b
                                                                        # (c12-R, docs/c12r-runbook.md §3.10; после k9)
  python scripts/prepare_kaggle_e006.py ... <флаги c20> --provenance --slug casmi26-e006-a0 --out e006_a0_kernel
                                                                        # A0 = c20, ячейка 0 с версиями входов (§54)
  python scripts/prepare_kaggle_e006.py ... <флаги c21> --ours-model A4R --ours-kernel casmi-train-a4ptrain --provenance \\
      --slug casmi26-e006-b0 --out e006_b0_kernel                       # B0 = c21 + A4R, та же ячейка 0
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import re
import sys
import textwrap
import zlib
from pathlib import Path

from casmi import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_e2_banks as EB  # noqa: E402
import e2banks_key as BK  # noqa: E402
from prepare_kaggle_fusion import OURS_CELL, ours_runner_source  # noqa: E402

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

PC_RUN_OLD = "PC = {}\ntry:\n    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'"
PC_WRITE_OLD = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n"
PC_WRITE_NEW = '''PC_JOIN_N, PC_JOIN_MAX_LIB = {n}, {max_lib}   # JOIN (kratosyan): PubChem join huseyinemreaksoy
assert CORE.count('\\nK = 25\\n') == 1, 'probe_core2: K = 25 не найден'
CORE = CORE.replace('\\nK = 25\\n', "\\nK = int(os.environ.get('CASMI_PC_K', 25))\\n")   # JOIN: глубина списка
os.environ['CASMI_PC_K'] = str(max(25, PC_JOIN_N))
''' + PC_WRITE_OLD
PC_LOADED_OLD = "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')\n"
PC_LOADED_NEW = '''PC_DEEP = {}                                 # JOIN: глубокий список — для инъекции; остальной E006 видит первые 25
for _m, _p in PC.items():
    PC_DEEP[_m] = dict(pc=list(_p['pc']), pc_fz=list(_p['pc_fz']), pc_keys=list(_p['pc_keys']),
                       best_pool_fz=_p.get('best_pool_fz'))
    for _k in ('pc', 'pc_fz', 'pc_keys'):
        _p[_k] = _p[_k][:25]
print('JOIN: deep PubChem lists', len(PC_DEEP), 'max depth', max([len(v['pc']) for v in PC_DEEP.values()] or [0]))
''' + PC_LOADED_OLD

ENGINE_OLD = "print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')\n"
ENGINE_ADD = '''PC_JOIN_SRC = {src!r}   # JOIN: pc_join.py из huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0)
open('/kaggle/working/pc_join.py', 'w').write(PC_JOIN_SRC)
if '/kaggle/working' not in sys.path:
    sys.path.append('/kaggle/working')
import pc_join
from casmi import frag as fragmod
pc_join.install(E, V, 'first')
print('JOIN: installed, N', PC_JOIN_N, 'max lib', PC_JOIN_MAX_LIB, flush=True)
'''

LOOP_INIT_OLD = "BASE, n_err = {}, 0\n"
LOOP_INIT_NEW = "BASE, n_err = {}, 0\nn_join, n_join_mol, n_join_err = 0, 0, 0   # JOIN\n"
RUN_OLD = '''        try:
            C, X, F, names, info = V.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
'''
RUN_NEW = '''        try:
            recs, _out = [], {}                      # JOIN: инъекция PubChem-кандидатов (pc_join), без неё — как в E006
            try:
                _p = PC_DEEP.get(mid) or PC_DEEP.get(str(mid))
                _gate = PC_JOIN_MAX_LIB if IS_RERUN else None     # коммит: join на каждой молекуле — баг должен уронить коммит
                if _p and PC_JOIN_N > 0 and (_gate is None or pc_join.library_max(E, spectra, target) < _gate):
                    _ix = pc_join.select_injection(_p, PC_JOIN_N)
                    recs = pc_join.build_records([_p['pc'][i] for i in _ix], [_p['pc_keys'][i] for i in _ix], chem, fragmod,
                                                 P.bits, fz=[_p['pc_fz'][i] for i in _ix])
                    recs = [r for r in recs if abs(r['mass'] - target) <= target * 30e-6]
            except Exception as e:
                if not IS_RERUN:
                    raise
                print('PC JOIN FAILED -> no injection', mid, repr(e)); recs = []; n_join_err += 1
            pc_join.set_injection(E, recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as e:
                if not recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(e)); n_join_err += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            _ji = pc_join.injected_info(E)
            n_join += len(_ji); n_join_mol += int(len(_ji) > 0)
            _out = {len(C.pid) - len(_ji) + t: d['pc_smiles'] for t, d in enumerate(_ji)}   # исходный SMILES PubChem
            pc_join.set_injection(E, [])
            if (gi + 1) % 50 == 0:                   # кэши строк pid < 0 по SMILES (~33 МБ на молекулу при N 50)
                for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                    if _fm in V.mods and hasattr(V.mods[_fm], _c):
                        getattr(V.mods[_fm], _c).clear()
            lib_max = float(info.get('lib_max', 0.0))
'''
APPEND_OLD = "seen.add(k); smis.append(C.smiles[i]); keys.append(k)"
APPEND_NEW = "seen.add(k); smis.append(_out.get(int(i), C.smiles[i])); keys.append(k)"
DONE_OLD = "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
DONE_NEW = DONE_OLD + "print('JOIN: injected rows', n_join, 'in', n_join_mol, 'molecules, failures', n_join_err, flush=True)\n"


ENG_WRITE_OLD = "ENG = {}\ntry:\n"
PAIRTAIL = r'''# PAIRTAIL (kratosyan): третий ранкер Engine 2 (imranarif536 V44 PairTail через shafiquatali/casmi26-pub-dreams)
def _pt_patch(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:70], s.count(old))
        s = s.replace(old, new)
    open(path, 'w').write(s)
_pt_patch(os.path.join(ENG_DIR, 'casmi_engine.py'), [
    ('def main(test_path, train_path, sample_path, our_rank_path, pv_rank_path, fp_model_paths, workers=4, limit=0, w_pv=0.88):',
     """def fit_lambda_rankers(rank_train_path, priors=(0.35, 0.55)):
    from lightgbm import LGBMRanker
    z = np.load(rank_train_path, allow_pickle=True)
    X, Y, S, G = z["X"], z["Y"], z["S"], z["G"]
    _, group = np.unique(G, return_counts=True)
    models = []
    for i, prior in enumerate(priors):
        model = LGBMRanker(objective="lambdarank", metric="map", eval_at=(1, 5, 25), lambdarank_truncation_level=25,
                           n_estimators=350, learning_rate=0.035, num_leaves=31, min_child_samples=80,
                           colsample_bytree=0.85, reg_lambda=1.0, random_state=20261003 + i, n_jobs=-1, verbosity=-1)
        model.fit(X, Y, group=group.astype(np.int32), sample_weight=np.where(S == 0, prior, 1.0 - prior))
        models.append(model)
    log(f"pair LambdaRank: {len(models)} models on {X.shape[0]:,} rows x {X.shape[1]} features")
    return models, [str(b) for b in z["blocks"]]


def main(test_path, train_path, sample_path, our_rank_path, pv_rank_path, fp_model_paths, pair_rank_path=None, workers=4, limit=0, w_pv=0.88):"""),
    ('out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)',
     'out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] if hasattr(m, "predict_proba") else m.predict(Xm) for m in rankers], axis=0)'),
    ('    del pvr\n',
     '    del pvr\n    s_pair = None\n    if pair_rank_path:\n        pair_models, pair_blocks = fit_lambda_rankers(pair_rank_path)\n'
     '        s_pair = score_molecules(recs, pair_models, pair_blocks, use_fp=True)\n        del pair_models\n'),
    ('    return subs, recs, {"pv": s_pv, "ours": s_ours}', '    return subs, recs, {"pv": s_pv, "ours": s_ours, "pair_lambda": s_pair}'),
])
_pt_patch(os.path.join(ENG_DIR, 'eng_runner.py'), [
    ("workers=os.cpu_count(), w_pv=0.88)", "pair_rank_path=E.find('sim_rank_rows_fppair.npz'), workers=os.cpu_count(), w_pv=0.88)"),
    ("    res = {}\n", """    pair = S['pair_lambda']
    def rank01(x):
        x = np.asarray(x, dtype=float)
        order = np.argsort(-x, kind='mergesort')
        ranks = np.empty(len(x), dtype=float); ranks[order] = np.arange(len(x))
        return 1.0 - ranks / max(1, len(x) - 1)
    chosen, gate_stats = {}, {'top1_locked_pair_tail': 0, 'baseline_only': 0}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        base = np.asarray(bl[mid], dtype=float)
        if pair is None or mid not in pair or len(pair[mid]) != len(base) or not np.isfinite(pair[mid]).all():
            chosen[mid] = base; gate_stats['baseline_only'] += 1
            continue
        score = 0.85 * rank01(base) + 0.15 * rank01(pair[mid]) + 1e-9 * base
        top = int(np.argmax(base)); score[top] = float(np.max(score)) + 1.0
        chosen[mid] = score; gate_stats['top1_locked_pair_tail'] += 1
    print('PAIRTAIL lambda gate', gate_stats, flush=True)
    bl = chosen
    res = {}
"""),
])
print('PAIRTAIL: engine and runner patched', flush=True)
'''
PAIRTAIL_CHECK_OLD = "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n"
PAIRTAIL_CHECK_NEW = (PAIRTAIL_CHECK_OLD + "    assert 'PAIRTAIL lambda gate' in rr.stdout, 'PairTail не отработал'\n")

GAP_FUSE3 = '''# OURS-GAP (kratosyan): слияние трёх списков по ключу метрики (как metric_fusion, третий список — наш A4P, вес beta)
OURS_GAP_BETA = {beta}
OURS_ALL_BETA = {beta_all}
OURS_NOGL_BETA = {beta_nogl}
def ours_metric_fusion3(first, second, third, identity, alpha, beta, offset=3.0, limit=40):
    scores, reps = {{}}, {{}}
    for cands, weight in ((first, 1.0), (second, alpha), (third, beta)):
        seen = set()
        for c in cands:
            key = identity(c)
            if key is None or key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
            reps.setdefault(key, c)
    ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [reps[k] for k in ordered], [scores[k] for k in ordered]
'''
GAP_BRANCH_OLD = '        elif ice_fallback and ice and not gl:\n'
GAP_BRANCH_NEW = '''        elif (ice_fallback and not gl and scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid)
              and not _finite_coverage(ice, candidates, keys)):
            # OURS-GAP (kratosyan): ни GLACIER, ни конечных ICE — наш A4P третьим голосом слияния
            candidates, scores = scope["ours_metric_fusion3"](first, engine["smiles"], scope["OURS"][mid],
                scope["metric_identity"], scope["ALPHA"], scope["OURS_GAP_BETA"], offset=scope["KRR"], limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["branch"] = "ours_gap"
''' + GAP_BRANCH_OLD
ALL_BRANCH_OLD = '        before = list(candidates)\n'
ALL_BRANCH_NEW = '''        _ob = scope.get("OURS_ALL_BETA") or (scope.get("OURS_NOGL_BETA") if not gl else None)
        if ice_fallback and _ob and scope.get("OURS", {}).get(mid):   # не в контроле E004
            # OURS-ALL / OURS-NOGL (kratosyan): наш A4P третьим голосом слияния у всех молекул (c5: 0.424, вредит) или
            # только без GLACIER — «пустые» и только ICEBERG (запасной ICE переставляет изомеры уже после слияния)
            candidates, scores = scope["ours_metric_fusion3"](first, engine["smiles"], scope["OURS"][mid],
                scope["metric_identity"], scope["ALPHA"], _ob, offset=scope["KRR"], limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["ours_all"] = True
''' + ALL_BRANCH_OLD
GAP_REPORT_OLD = '            "fallback_rows": sum(a["branch"] == "ice_fallback" for a in audits),\n'
GAP_REPORT_NEW = GAP_REPORT_OLD + ('            "ours_gap_rows": sum(a["branch"] == "ours_gap" for a in audits),\n'
                                   '            "ours_all_rows": sum(bool(a.get("ours_all")) for a in audits),\n')

# OURS-KERNEL: модель --ours-model из выхода кернела обучения. В выходе два файла <MODEL>.json — models/ (модель) и
# results/ (оценка), а find нашего ноутбука берёт первое совпадение glob: подключается только папка models/
OURS_KERNEL_AT = "    print('ours input:', sorted(os.listdir(_oi)), flush=True)\n"
OURS_KERNEL_LINK = """    # OURS-KERNEL (kratosyan): из выхода {kernel} — только папка models/ с {model}.json (в results/ — одноимённая оценка)
    _kd = [h for pat in ('/kaggle/input/{{s}}', '/kaggle/input/*/{{s}}', '/kaggle/input/*/*/{{s}}')
           for h in glob.glob(pat.format(s={kernel!r})) if os.path.isdir(h)]
    _km = sorted({{os.path.dirname(p) for _k in _kd
                  for p in glob.glob(os.path.join(_k, '**', 'models', {model_json!r}), recursive=True)}}, key=len)
    assert _km, ('OURS-KERNEL: нет models/{model}.json', {kernel!r}, _kd)
    if not os.path.exists(os.path.join(_oi, {kernel!r})):
        os.symlink(_km[0], os.path.join(_oi, {kernel!r}))
"""


PSEUDO_COMP_OLD = "COMP = os.path.dirname(find('test.parquet'))\n"
PSEUDO_COMP_NEW = PSEUDO_COMP_OLD + """# PSEUDO (kratosyan): псевдотест MassBank (scripts/build_pseudotest.py) вместо test.parquet — тот же train
_pt = find('pseudo_test.parquet'); _ps = os.path.join(os.path.dirname(_pt), 'pseudo_sample_submission.csv')
_pd = '/kaggle/working/pseudo_comp'; os.makedirs(_pd, exist_ok=True)
if not os.path.exists(os.path.join(_pd, 'train.parquet')):
    os.symlink(os.path.join(COMP, 'train.parquet'), os.path.join(_pd, 'train.parquet'))
import shutil; shutil.copy(_pt, os.path.join(_pd, 'test.parquet')); shutil.copy(_ps, os.path.join(_pd, 'sample_submission.csv'))
COMP = _pd
print('PSEUDO: COMP ->', COMP, flush=True)
"""
PSEUDO_ENG_FILL = """# PSEUDO (kratosyan): Engine 2 выдаёт списки не для всех молекул псевдотеста (на скрытом тесте — для всех,
# E006 это проверяет) — недостающим пустой список: финальное слияние оставит им базовый список
_te_ids = set(pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
_miss = sorted(_te_ids - set(map(str, ENG)))
for _m in _miss:
    ENG[_m] = {'smiles': [], 'keys': []}
print('PSEUDO: Engine 2 без списка:', len(_miss), _miss[:10], flush=True)
"""
PSEUDO_PRE_OLD = "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n"
PSEUDO_PRE_NEW = "    assert comp == '/kaggle/working/pseudo_comp', comp   # PSEUDO: псевдотест\n"
# PSEUDO-E1 (только --pseudo): снимок Engine 1 для дампа (X1, правило лидера «проверка фрагментов», вариант e1 —
# casmi.fragleader / scripts/x1_gate.py). Ячейка ICE переставляет BASE и обрезает его до (smis[:25], keys[:25], lib_max),
# так что к ячейке дампа скоров ранкера E1 уже нет; снимок — отдельной ячейкой сразу после ячейки BASE.
PSEUDO_E1_AT = "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}\n"
PSEUDO_E1_TAG = "# PSEUDO-E1 (kratosyan)"
PSEUDO_E1_CELL = r"""# PSEUDO-E1 (kratosyan): снимок Engine 1 для офлайн-гейта X1 (scripts/x1_gate.py, вариант e1 правила «проверка
# фрагментов»): скоры ранкера E1 после поправки популярности (BASE[m][3]) и формулы (BASE[m][4]) в порядке хвоста BASE
# (= lists.base_tail дампа), до перестановки и обрезки BASE ячейкой ICE. Только запись: списки не меняются; сбой снимка
# прогон не роняет — тогда в дампе нет base_e1 (x1_gate.py откажет варианту e1).
try:
    PSEUDO_E1 = {str(_m): dict(keys=list(_v[1]), scores=[float(_x) for _x in _v[3]], forms=[str(_f) for _f in _v[4]])
                 for _m, _v in BASE.items()}
    print('PSEUDO-E1: Engine 1 scores snapshot for', len(PSEUDO_E1), 'molecules', flush=True)
except Exception as _e:
    PSEUDO_E1 = None
    print('PSEUDO-E1 FAILED -> no base_e1 in the dump:', repr(_e), flush=True)
"""
PSEUDO_DUMP = r'''# PSEUDO-DUMP (kratosyan): всё для офлайн-оценки вариантов финального слияния (scripts/pseudo_eval.py; формат — K3 в
# docs/benchmark-plan.md): списки до rank2, список PubChem до перестановки ICE / GL (pc_raw), ключи Engine 2 и BASE (на
# бенчмарке — и хвоста BASE со сгенерированными Engine 1: base_tail_keys / base_gen), OURS_CONF, покрытие ICE / GL,
# константы и исходники ячеек слияния. Ключи SMILES — по keys_mode: 'offline' — в ядре
# только даровые (pc_keys PubChem-канала и ключи Engine 2 — тот же score_key; key = ident[0] у SMILES без стереометок
# @ / \, если ключ метрики уже посчитан финальным проходом — PSEUDO_IDENT), прочие null: их досчитывает
# scripts/pseudo_keys.py (RDKit 2026.3.3, chem.py с sha256 meta.chem_sha256); 'kernel' — недостающие считаются здесь
# (~0.5 с на SMILES: на 141 молекуле было больше часа). Итоговый сабмит (после rank2 и FILL) — pseudo_dump_final.json,
# сведения о прогоне целиком (счётчики ключей, мета ICE / GLACIER, BENCH_INFO) — pseudo_dump_run.json.
import inspect, base64, math, zlib
PSEUDO_KEYS_MODE = __KEYS_MODE__
_lists = {}
for _name, _d in (('prefusion', PREFUSION_LISTS), ('base_tail', BASE_TAIL_CANDIDATES), ('fusion_overflow', FUSION_OVERFLOW),
                  ('ours', globals().get('OURS', {}))):
    _lists[_name] = {str(k): list(v) for k, v in _d.items()}
_lists['engine'] = {str(k): v['smiles'] for k, v in ENG.items()}
_lists['pubchem'] = {str(k): list(v.get('pc', [])) for k, v in PC.items()}
for _f in ('submission.csv', 'submission_reference.csv', 'submission_e004_control.csv'):
    _lists[_f] = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv(_f).itertuples(index=False)}
_pc_raw = {}                              # выход раннера PubChem: ячейка ICEBERG переставляет PC[m]['pc'] на месте
if PC:
    try:
        _pc_raw = json.load(open('/kaggle/working/pc_lists.json'))
    except Exception as _e:
        print('PSEUDO-DUMP: pc_lists.json not read -> pc_raw empty:', repr(_e), flush=True)
_free = {}                                # даровые ключи: их уже посчитали PubChem-канал и Engine 2
_pairs = [(_v.get('pc') or [], _v.get('pc_keys') or []) for _v in list(PC.values()) + list(_pc_raw.values())]
_pairs += [(_v.get('smiles') or [], _v.get('keys') or []) for _v in ENG.values()]
for _ss, _ks in _pairs:
    for _s, _k in zip(_ss, _ks):
        if _s and _k:
            _free.setdefault(_s, _k)
_all = sorted({s for _d in list(_lists.values()) + [{k: v.get('pc') or [] for k, v in _pc_raw.items()}]
               for v in _d.values() for s in v if s})
_seen = globals().get('PSEUDO_IDENT') or {}
_t0 = time.time()
_smi, _kst = {}, dict(smiles=len(_all), free=0, from_ident=0, kernel_key=0, kernel_ident=0, ident=0, null_key=0)
for _s in _all:
    _id, _k = _seen.get(_s), _free.get(_s)
    _kst['free'] += _k is not None
    if _k is None and _id is not None and not any(_c in _s for _c in '@/\\'):
        _k = _id[0]
        _kst['from_ident'] += 1
    if PSEUDO_KEYS_MODE == 'kernel':
        if _k is None:
            _k = chem.score_key(_s)
            _kst['kernel_key'] += 1
        if _s not in _seen:
            _id = metric_identity(_s)
            _kst['kernel_ident'] += 1
    _kst['ident'] += _id is not None
    _kst['null_key'] += _k is None
    _smi[_s] = dict(key=_k, formula=_form2(_s), ident=_id)
print('PSEUDO-DUMP: SMILES', len(_all), '| keys_mode', PSEUDO_KEYS_MODE, json.dumps(_kst), f'{time.time() - _t0:.0f}s',
      flush=True)
_mols = sorted(set(te.molecule_id.astype(str)))
_dump = dict(lists=_lists, smiles=_smi, ice={m: ICE_SCORES.get(m, {}) for m in _mols} if isinstance(ICE_SCORES, dict) else {},
             gl={m: gl_of(m) for m in _mols}, lib_max={str(k): float(v[2]) for k, v in BASE.items()},
             pc_meta={str(k): {kk: v.get(kk) for kk in ('fz_top', 'best_pool_fz', 'S', 'top_pop')} for k, v in PC.items()},
             consts=dict(ALPHA=ALPHA, KRR=KRR, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM, LIB_TAU=LIB_TAU,
                         OURS_GAP_BETA=globals().get('OURS_GAP_BETA')),
             sources={n: inspect.getsource(mod) for n, mod in (('gl_fuse', gl_fuse), ('ice_fuse', ice_fuse))})
_fr = globals().get('FACTORIAL_REPORT') or {}   # окно и запасной ICE оверлея E006 (run_overlay)
_dump['consts'].update(S_TAU=globals().get('S_TAU'), POP_TAU=globals().get('POP_TAU'), SLOTS_AGG=globals().get('SLOTS_AGG'),
                       SLOTS_GENTLE=globals().get('SLOTS_GENTLE'), REL_TH=globals().get('REL_TH'),
                       PC_REL_PROMO=globals().get('PC_REL_PROMO', __PC_REL_PROMO__), TOPN=globals().get('TOPN'),
                       POOLPOP_MU=globals().get('POOLPOP_MU'), CELL19_ICE=globals().get('CELL19_ICE'),
                       BASE_ICE=globals().get('BASE_ICE'), ICE_PC=globals().get('ICE_PC'),
                       OURS_ALL_BETA=globals().get('OURS_ALL_BETA'), OURS_NOGL_BETA=globals().get('OURS_NOGL_BETA'),
                       RANK2_MODE=__RANK2_MODE__, WINDOW=_fr.get('window'), ICE_FALLBACK=_fr.get('ice_fallback'))
# исходники ячеек слияния сборщика (перестановка только покрытых, rank2) — переигровка берёт их отсюда, не из сборщика
_dump['sources'].update({_n: zlib.decompress(base64.b64decode(_b)).decode() for _n, _b in __SOURCES__.items()})
def _nfin(d):
    """Число конечных скоров симулятора в {SMILES | ключ: скор | None}."""
    n = 0
    for v in (d or {}).values():
        try:
            n += v is not None and math.isfinite(float(v))
        except (TypeError, ValueError):
            pass
    return n
_ice_in = globals().get('cands') if isinstance(globals().get('cands'), dict) else {}     # вход ICE (ячейка ICEBERG)
_ice_order = {str(m): i for i, m in enumerate(sorted(BASE, key=lambda m: BASE[m][2]))}   # её порядок под бюджет
_ice_d = ICE_SCORES if isinstance(ICE_SCORES, dict) else {}
_gl_d = GL_SCORES if isinstance(GL_SCORES, dict) else {}
_mh = set(te.loc[te.adduct == '[M+H]+', 'molecule_id'].astype(str))
_stage = {}
for _sn, _p in (('ice', 'ice_work/ice_out.json.meta.json'), ('glacier', 'gl_work/gl_out.json.meta.json')):
    try:
        _stage[_sn] = json.load(open(_p))
    except Exception as _e:
        _stage[_sn] = dict(status='missing', error=repr(_e))
_cf = getattr(chem, '__file__', None)     # chem.py, которым посчитаны ключи (Engine 1: MIT-порт)
_dump.update(
    meta=dict(keys_mode=PSEUDO_KEYS_MODE, chem_sha256=sha256(_cf) if _cf and os.path.isfile(_cf) else None,
              rdkit=rdkit.__version__, bench=__BENCH__, holdout_models=__HOLDOUT__),
    eng_keys={str(k): list(v.get('keys') or []) for k, v in ENG.items()},
    base_keys={str(k): list(v[1]) for k, v in BASE.items()},
    pc_raw={str(k): list(v.get('pc') or []) for k, v in _pc_raw.items()},
    pc_raw_fz={str(k): list(v.get('pc_fz') or []) for k, v in _pc_raw.items()},
    ours_conf={str(k): v for k, v in (globals().get('OURS_CONF') or {}).items()},
    ice_meta={m: dict(order=_ice_order.get(m), n_input=len(_ice_in.get(m) or []), n_scored=len(_ice_d.get(m) or {}),
                      n_finite=_nfin(_ice_d.get(m))) for m in _mols},
    gl_meta={m: dict(mh=m in _mh, n_scored=len(_gl_d.get(m) or {}), n_finite=_nfin(_gl_d.get(m))) for m in _mols})
_btk = globals().get('BASE_TAIL_KEYS')          # бенчмарк: снимок ячейки контроля — до обрезки BASE ячейкой ICE до 25
if _btk is not None:                            # ключи хвоста BASE и сгенерированные Engine 1
    _dump.update(base_tail_keys=_btk, base_gen=globals().get('BASE_GEN'))
_pe1 = globals().get('PSEUDO_E1')               # X1 (только --pseudo): скоры E1 в порядке base_tail — ячейка PSEUDO-E1
if _pe1 is not None:
    _dump.update(base_e1=_pe1)
def _jd(o):
    try:
        return float(o)
    except Exception:
        return str(o)
json.dump(_dump, open('/kaggle/working/pseudo_dump.json', 'w'), default=_jd)
# прогон целиком (у шардов одного бенчмарка — разное, в дампе поля по молекулам и общие) — отдельным файлом: счётчики
# ключей, chem.py, мета ICE / GLACIER, BENCH_INFO (фильтр train, маски, контроль)
json.dump(dict(keys=_kst, chem_file=_cf, stage_meta=_stage, bench=globals().get('BENCH_INFO')),
          open('/kaggle/working/pseudo_dump_run.json', 'w'), default=_jd)
print('PSEUDO-DUMP written', os.path.getsize('/kaggle/working/pseudo_dump.json') // 1024, 'KB', flush=True)
'''
PSEUDO_DUMP_KEYS = ("offline", "kernel")   # keys_mode дампа (--dump-keys; по умолчанию offline)
# метка ячейки, после которой встаёт PSEUDO-IDENT (ячейка метрики финального прохода: lru_cache metric_identity)
PSEUDO_IDENT_AT = "@lru_cache(maxsize=150000)\ndef metric_identity(smiles):\n"
PSEUDO_IDENT_CELL = r'''# PSEUDO-IDENT (kratosyan): metric_identity с записью результатов — дамп (PSEUDO-DUMP, keys_mode 'offline') берёт уже
# посчитанные ключи метрики даром, а не считает их заново (канонизация таутомеров — ~0.5 с на SMILES). Поведение то же:
# внутри — тот же lru_cache ячейки метрики; safe_extend / first_ranks, оверлей и rerank_row зовут metric_identity по
# глобальному имени, то есть уже эту обёртку. Обёртка — присваиванием, не вторым def: scripts/pseudo_keys.py --nb берёт
# ячейку метрики как единственную с определением metric_identity.
PSEUDO_IDENT = {}
_pseudo_metric_identity = metric_identity
def _pseudo_ident(smiles):
    out = _pseudo_metric_identity(smiles)
    PSEUDO_IDENT[smiles] = out
    return out
metric_identity = _pseudo_ident
print('PSEUDO-IDENT: metric_identity records its results for the dump', flush=True)
'''
PSEUDO_DUMP_FINAL = r'''# PSEUDO-DUMP-FINAL (kratosyan): итоговый submission.csv — после rank2 и предохранителя FILL, то есть ровно то, что уходит
# в сабмит (K3): pseudo_dump_final.json {lists: {final: {mid: [SMILES]}}}; pseudo_eval.Replay.verify сверяет с ним
# переигровку всей цепочки (PSEUDO-DUMP — список до rank2). rank2_applied — ячейка rank2 дошла до конца (последним шагом
# пишет probe_applied.txt): при её сбое --robust возвращает submission.csv E006 (на бенчмарке IS_RERUN — сбой не роняет
# прогон), файла нет, а _st — частичный; переигровка тогда берёт режим rank2 'off', а не RANK2_MODE сборки.
_fin = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv('submission.csv').itertuples(index=False)}
_r2 = os.path.exists('probe_applied.txt')
json.dump(dict(lists=dict(final=_fin), rank2_applied=_r2, stats=dict(rank2=globals().get('_st'))),
          open('/kaggle/working/pseudo_dump_final.json', 'w'), default=str)
print('PSEUDO-DUMP-FINAL written', len(_fin), 'rows | rank2 applied', _r2,
      os.path.getsize('/kaggle/working/pseudo_dump_final.json') // 1024, 'KB', flush=True)
'''


# ZOLI (kratosyan): основной поиск V7 сокомандника zoli800 (свой движок: модели «спектр → фингерпринт», каталог +
# экран PubChem, ранкеры) без GLACIER и без генерации — только для молекул без [M+H]+ (у E006 там нет GLACIER);
# его список — ещё один голос слияния в пробелах симуляторов. Использование согласовано с автором (2026-10-15).
# Проверка: casmi-zoli-core-check (20 молекул, 430 с).
ZOLI_DATASETS = ["zoli800/casmi-pubchem-screen-v2", "zoli800/casmi-v3-assets", "zoli800/casmi-v4-evidence-assets",
                 "zoli800/casmi-v4-offline-torch", "zoli800/casmi-v6-chemical-production-serial-inputs",
                 "zoli800/casmi-v4-release"]
ZOLI_CELL = """# ZOLI (kratosyan): основной поиск V7 zoli800 без GLACIER/генерации для молекул без [M+H]+ → ZOLI {{mid: [SMILES]}}
ZOLI_GAP_BETA = {beta}
ZOLI = {{}}
def _zoli_run():
    import json as _j, shutil as _sh, pyarrow.parquet as _pq, pyarrow as _pa
    from pathlib import Path as _P
    _I = _P('/kaggle/input')
    def _u(name):
        p = list(_I.rglob(name)); assert len(p) == 1, (name, p); return p[0]
    SOURCE = _u('casmi_v4_release_manifest.json').parent; ORIGINAL = _u('casmi_v3_asset_manifest.json').parent
    EVIDENCE = _u('extension_manifest.json').parent; TORCH = _u('offline_torch_manifest.json').parent
    PUBCHEM = _u('pubchem_candidates.sqlite'); PACK = _u('chemical_production_manifest.json').parent
    release = _j.loads((SOURCE / 'casmi_v4_release_manifest.json').read_text())
    W = _P('/tmp/zoli'); CODE = W / 'code'; _sh.copytree(SOURCE / 'src', CODE, dirs_exist_ok=True)
    for q in (PACK / 'baseline_runtime').glob('*.py'):
        _sh.copy2(q, CODE / q.name)
    ver = f'{{sys.version_info.major}}.{{sys.version_info.minor}}'; cpv = 'cp' + ver.replace('.', '')
    sci = _j.loads((ORIGINAL / 'wheelhouse/manifest.json').read_text())
    fw = _j.loads((TORCH / 'offline_torch_manifest.json').read_text())
    wh = [str(ORIGINAL / 'wheelhouse' / r['wheels'][ver]) for r in sci['core'].values()]
    wh += [str(TORCH / q) for q in fw['python'][ver]] + [str(next(EVIDENCE.rglob('ms_entropy-*' + cpv + '-*x86_64.whl')))]
    CORE = W / 'core'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', '--target', str(CORE), *wh],
                   check=True, timeout=900)
    zenv = dict(os.environ, PYTHONPATH=os.pathsep.join([str(CORE), str(CODE)]), OMP_NUM_THREADS='4', POLARS_MAX_THREADS='4',
                NUMBA_CACHE_DIR=str(W / 'numba'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0, str(CODE))
    from asset_overlay_v4 import assemble_assets
    sys.path.remove(str(CODE))
    A = assemble_assets(ORIGINAL, SOURCE, W / 'assets', ['solution_config.json', *release['model_files'], *release['catalog_overrides']])
    cfg = _j.loads((A / 'solution_config.json').read_text()); cfg['glacier']['enabled'] = False
    (A / 'solution_config.json').write_text(_j.dumps(cfg, indent=2))
    EXT = W / 'ext'; EXT.mkdir(exist_ok=True)
    for name in ('analog_index', 'public_fp'):
        if not (EXT / name).exists():
            (EXT / name).symlink_to(EVIDENCE / name, target_is_directory=True)
    t = _pq.read_table(os.path.join(COMP, 'test.parquet'))
    mids, adds = t['molecule_id'].to_pylist(), t['adduct'].to_pylist()
    sel = set(mids) - {{m for m, a in zip(mids, adds) if a == '[M+H]+'}}
    if not sel:
        return {{}}
    sub = W / 'test'; sub.mkdir(exist_ok=True)
    _pq.write_table(t.filter(_pa.array([m in sel for m in mids])), sub / 'test.parquet')
    r = subprocess.run([sys.executable, str(CODE / 'infer_fast_v6.py'), '--train', os.path.join(COMP, 'train.parquet'),
                        '--test', str(sub / 'test.parquet'), '--assets', str(A), '--pubchem', str(PUBCHEM),
                        '--extensions', str(EXT), '--output', str(W / 'out'), '--device', 'cpu',
                        '--total-budget-seconds', '5400'], env=zenv, capture_output=True, text=True, timeout=6000)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    rows = pd.read_csv(W / 'out' / 'submission.csv', dtype=str)
    return {{str(m): str(s).split(';') for m, s in zip(rows.molecule_id, rows.smiles)}}
try:
    _t0 = time.time(); ZOLI = _zoli_run()
    print('zoli lists', len(ZOLI), f'{{time.time() - _t0:.0f}}s', flush=True)
except Exception as _e:
    print('ZOLI FAILED -> without zoli:', repr(_e), flush=True)
def ours_metric_fusion_n(lists, identity, offset=3.0, limit=40):
    scores, reps = {{}}, {{}}
    for cands, weight in lists:
        seen = set()
        for c in cands:
            key = identity(c)
            if key is None or key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
            reps.setdefault(key, c)
    ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [reps[k] for k in ordered], [scores[k] for k in ordered]
"""
GAP_BRANCH_ZOLI = '''        elif (ice_fallback and not gl and not _finite_coverage(ice, candidates, keys)
              and ((scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid))
                   or (scope.get("ZOLI_GAP_BETA") and scope.get("ZOLI", {}).get(mid)))):
            # OURS-GAP + ZOLI (kratosyan): ни GLACIER, ни конечных ICE — наш A4P и список zoli800 голосами слияния
            _lists = [(first, 1.0), (engine["smiles"], scope["ALPHA"])]
            if scope.get("OURS_GAP_BETA") and scope.get("OURS", {}).get(mid):
                _lists.append((scope["OURS"][mid], scope["OURS_GAP_BETA"]))
            if scope.get("ZOLI_GAP_BETA") and scope.get("ZOLI", {}).get(mid):
                _lists.append((scope["ZOLI"][mid], scope["ZOLI_GAP_BETA"]))
                audit["zoli"] = True
            candidates, scores = scope["ours_metric_fusion_n"](_lists, scope["metric_identity"], offset=scope["KRR"],
                                                               limit=window)
            keys = [scope["chem"].score_key(s) or s for s in candidates]
            audit["branch"] = "ours_gap"
''' + GAP_BRANCH_OLD


# MSNET (kratosyan): скоры MSNet (спектры молекулы ↔ кандидат; модель на трудных декоях, casmi.msnet_infer — код из
# casmi-code-gnn, модель — casmi-msnet-models) для кандидатов финального слияния (списки движков 1 и 2); слагаемое
# MS_LAM · z(MSNet) рядом с GLACIER в перестановке групп одной формулы. Псевдотест (MLU, растительные NP): 0.836 → 0.850.
# E2RANK2 (antriksharya/casmi26-e006-e2rank2, LB 0.442 на E006; ячейка дословно из seyitkaangunes/casmi26-e006-pubchem-
# promo-rel-150-lb-0-446): если топ-1 Engine 2 (ENG) по score_key не совпадает с итоговым первым — он вставляется вторым. Это не
# ключ метрики (X7, docs/gpt-audit-2026-11-04.md §2): ячейка ниже говорит иначе, но её текст менять нельзя, он в сборках A0 / B0.
# Последней ячейкой, после _factorial_entry; с --pairtail топ-1 Engine 2 тот же (PairTail его закрепляет).
E2RANK2_CELL = '''# E2RANK2 (kratosyan fork): ячейка antriksharya/casmi26-e006-e2rank2 (через seyitkaangunes LB 0.446) без изменений
# ---- E006 + engine-2 cell, MODE = 'rank2' ----
# probe : x1 where it differs from E006 r1, else CCO          | r1probe: E006 r1 where x1 differs, else CCO
# swap  : on disagreement [x1] + E006 list (metric-key dedup)  | rank2  : on disagreement r1, x1, rest of E006 list
MODE = 'rank2'
import shutil as _shp
from rdkit import Chem as _Chp
_shp.copyfile('submission.csv', 'submission_e006.csv')
_sub = pd.read_csv('submission_e006.csv')
def _keyp(s):
    if not isinstance(s, str) or not s or s == 'CCO':
        return None
    try:
        return (chem.score_key(s) or None) if _Chp.MolFromSmiles(s) is not None else None
    except Exception:
        return None
_st = dict(rows=0, x1_missing=0, x1_invalid=0, same_as_r1=0, guess=0)
_rows = []
for m, s in zip(_sub.molecule_id, _sub.smiles):
    _st['rows'] += 1
    toks = [t for t in str(s).split(';') if t]
    r1 = toks[0] if toks else 'CCO'
    e = ENG.get(str(m)) if isinstance(ENG, dict) else None
    l = [x for x in (e.get('smiles') or []) if x and x != 'CCO'] if e else []
    out = 'CCO'
    if not l:
        _st['x1_missing'] += 1
    else:
        kx = _keyp(l[0])
        if kx is None:
            _st['x1_invalid'] += 1
        elif kx == _keyp(r1):
            _st['same_as_r1'] += 1
        else:
            _st['guess'] += 1
            if MODE == 'probe':
                out = l[0]
            elif MODE == 'r1probe':
                out = r1
            else:
                x1 = l[0]
                new = [x1] + toks if MODE == 'swap' else toks[:1] + [x1] + toks[1:]
                seen, out_l = set(), []
                for t in new:
                    k = _keyp(t) or t
                    if k not in seen:
                        seen.add(k); out_l.append(t)
                out = ';'.join(out_l[:25])
    if MODE in ('swap', 'rank2') and out == 'CCO':
        out = str(s)
    _rows.append((m, out))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_sub) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('probe_applied.txt', 'w').write(json.dumps(_st))
print(f'E006 ENGINE-2 CELL APPLIED mode={MODE}:', json.dumps(_st), flush=True)
'''
# порог продвижения топ-1 PubChem по структурному отрыву (seyitkaangunes: 250 → 150 даёт 0.442 → 0.446)
PC_REL_OLD = "or (rel > 250.0):"
PC_REL_NEW = "or (rel > {rel!r}):  # kratosyan fork: E006 250.0"

# ---- --pc-cand-gate: гейт pc465 (sanpier/pubchem-neural025-lb-0-466 V2, run 361467701, LB 0.464 → 0.465; повтор —
# dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures V26, run 361683020; docs/public-notebooks-2026-10-24.md §2.1)
# Продвижение PubChem на 1-е место решается по доказательствам лидера канала (fz_top — лучшее сырое f·z вне пула, S и
# top_pop — лидера по S до ICE/GL), а на 1-е место встаёт лидер списка ПОСЛЕ перестановки ICE/GL (ячейка ICE/GLACIER
# переставляет p['pc'] / p['pc_keys'], гейт видит прежние числа). Патч — строки sanpier V2 дословно: probe_one (V17_PATCH)
# хранит по каждому ключу списка promotion_evidence[k] = {smiles, raw_fz, S, pop}, раннер кладёт его в pc_lists.json,
# слияние берёт доказательства текущего лидера pc_keys[0]: (S > S_TAU и pop ≥ POP_TAU) или raw_fz − best_pool_fz > порога
# rel (тот же, что у старого гейта: E006 250.0 / --pc-rel); слоты (REL_TH) — по rel канала, как раньше. Константы гейта
# у V2 и у нас те же (S_TAU 6.0, POP_TAU 5.0, REL_TH 600, rel 150 с --pc-rel 150), входы канала — нет. У V2 (и у V26,
# hailonglv — одна родословная): f·z с третьей FPNet fold0 (V2: 1.5·mean(A, B, fold0) = mean(A, B) + 0.5·fold0; V26 /
# hailonglv: z_AB + 0.5·mean(fold)), окно — объединение хранилищ (основное + delta_pc + growth_pc), pop = log1p SID +
# log1p PMID + SRC_BONUS 0.5 + NP_BONUS 1.0 + LOTUS_W 0.5·ln(1 + ссылок LOTUS) + _SYN_W 0.5·синонимы, POP_LAM 0.15. У нас
# (E006): пара A+B, одно хранилище, pop = log1p SID + log1p PMID, POP_LAM 0.25. Внутри нашей линии единицы согласованы
# (S, pop, raw_fz — из нашего probe_one, те же величины, что у старого гейта; 150 — порог --pc-rel), но 150 у V2 — другой
# отрыв: +0.001 V2 (три повтора одной родословной, реплей V2: 5 смен из 101, все True → False) к c15 не переносится —
# эффект у нас не измерен. Отличия от V2: вместо assert'ов (нет доказательств / не тот SMILES / нечисловые) — у
# этой молекулы старый гейт (как hailonglv/casmi26-v16-candidate-aware-promotion; guhongbin v499 упал на assert), счёт
# откатов в логе и run_manifest; rr.check_returncode() V2 — только громкий лог: ненулевой код выхода раннера (например,
# падение на выходе после json.dump) у E006 не выключал канал и здесь не выключает, а старый pc_lists.json удаляется до
# запуска (unlink V2, в try). Канал E006 и его единицы — в c-линии и с --pc-e1 (m-линия: тот же код канала на нашей паре
# FPNet той же архитектуры, гейт уже в этих единицах); --pc-ours (свой канал, Calibration.apply) — отказ.
PCG_PROBE_AT = "# ---- v17 patch: popularity prior"          # литерал V17_PATCH (CORE тоже содержит probe_one)
PCG_PROBE = [
    ("    out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()\n",
     "    # PC-CAND-GATE (kratosyan; sanpier V2): S, pop и сырое f·z каждого ключа списка — для гейта продвижения\n"
     "    promotion_evidence = {}\n"
     "    out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()\n"),
    ("        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]])); "
     "out_sc.append(float(sc[j]))\n",
     "        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]])); "
     "out_sc.append(float(sc[j]))\n"
     "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
     "                                     S=float(sc[j]), pop=float(pop[idx[j]]))\n"),
    ("    diag['n_listed'] = len(out)\n",
     "    diag['n_listed'] = len(out)\n    diag['promotion_evidence'] = promotion_evidence\n")]
PCG_RUNNER_AT = "PubChem-only channel for the final submission"
PCG_RUNNER = [("            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), "
               "top_pop=d.get('top_pop', 0.0), **extra[mid])\n",
               "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), "
               "top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])\n")]
PCG_UNLINK_AT = "print('v17 patch appended to probe_core2:', 'def probe_one' in V17_PATCH)\n"
PCG_UNLINK = """try:                                     # PC-CAND-GATE (kratosyan; sanpier V2): pc_lists.json прежнего прогона не читается
    Path('/kaggle/working/pc_lists.json').unlink(missing_ok=True)
except Exception as e:
    print('PC-CAND-GATE: old pc_lists.json not removed:', repr(e), flush=True)
"""
PCG_RC_AT = "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
PCG_RC = """    if rr.returncode != 0:               # PC-CAND-GATE: V2 — rr.check_returncode(); здесь лог, файл этого прогона читается
        print('PUBCHEM RUNNER EXIT CODE', rr.returncode, '-> pc_lists.json of this run is read if it was written',
              flush=True)
"""
PCG_MERGE_MARK = "def promote(base, base_keys, pc, pc_keys, slots, n=25):"
PCG_FN_AT = "rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0)\n"
PCG_FN = '''def candidate_promotion_evidence(p):
    """PC-CAND-GATE (kratosyan): доказательства текущего лидера списка PubChem (после ICE/GL) по его ключу — sanpier V2
    (LB 0.465), dmitriigluzdov V26 → ((S, pop, rel), None). Нет / не тот SMILES / нечисловые → (None, причина): у молекулы
    старый гейт (hailonglv); вместо assert'ов V2 — скрытый прогон из-за гейта не падает."""
    try:
        key = p['pc_keys'][0]
        evidence = (p.get('promotion_evidence') or {}).get(key)
        if not isinstance(evidence, dict):
            return None, 'missing'
        if evidence.get('smiles') != p['pc'][0]:
            return None, 'mismatch'
        S, pop, raw = (float(evidence[x]) for x in ('S', 'pop', 'raw_fz'))
        if not all(np.isfinite(v) for v in (S, pop, raw)):
            return None, 'nonfinite'
        # Preserve the baseline's no-pool-evidence convention.
        rel = raw - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        return (S, pop, rel), None
    except Exception as e:
        return None, 'error ' + type(e).__name__


def candidate_leader_moved(p):
    """PC-CAND-GATE (kratosyan, только аудит): сменил ли ICE/GL лидера списка — первый ключ promotion_evidence (порядок
    probe_one) против pc_keys[0], и у молекул с откатом; без доказательств — None."""
    try:
        ev = p.get('promotion_evidence')
        return bool(next(iter(ev)) != p['pc_keys'][0]) if isinstance(ev, dict) and ev and p.get('pc_keys') else None
    except Exception:
        return None


promotion_audit = []
'''
PCG_GATE_OLD = ("        S = p.get('S'); pop_top = float(p.get('top_pop') or 0.0)\n"
                "        # Skomuro LB 0.403 Rule: Promote on Popularity OR Structure-Evidence Margin!\n"
                "        # rel > 250 captures confident PubChem outliers that popularity alone misses\n"
                "        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) __TAIL__\n")
PCG_GATE_NEW = """        # PC-CAND-GATE (kratosyan; sanpier V2, dmitriigluzdov V26): продвижение на 1-е место — по доказательствам лидера
        # списка после ICE/GL (его S, pop и сырое f·z против best_pool_fz), пороги прежние; без них — старый гейт (hailonglv)
        old_S = p.get('S'); old_pop = float(p.get('top_pop') or 0.0)
        old_promote = bool((old_S is not None and float(old_S) > S_TAU and old_pop >= POP_TAU) or rel > __REL__)
        _ev, _why = candidate_promotion_evidence(p)
        if _ev is None:
            S, pop_top, candidate_rel, new_promote = None, None, None, old_promote
        else:
            S, pop_top, candidate_rel = _ev
            new_promote = bool((S > S_TAU and pop_top >= POP_TAU) or candidate_rel > __REL__)
        promotion_audit.append(dict(molecule_id=mid, leader_key=p['pc_keys'][0] if p.get('pc_keys') else None,
            leader_smiles=p['pc'][0], original_S=old_S, original_pop=old_pop,
            channel_rel=rel, candidate_S=S, candidate_pop=pop_top, candidate_rel=candidate_rel,
            old_promote=old_promote, new_promote=new_promote, changed=old_promote != new_promote, fallback=_why,
            leader_moved=candidate_leader_moved(p)))
        # Only promotion uses candidate-specific evidence; interleaving slots retain channel rel.
        if new_promote:
"""
PCG_STATS_AT = "print('merge stats', stats)\n"
PCG_STATS = """_pa = promotion_audit                    # PC-CAND-GATE (kratosyan): итог гейта; строки — pubchem_promotion_audit.csv (V2)
PC_CAND_GATE = dict(rel_promo=__REL__, lists=None, lists_evidence=None, eligible=len(_pa),
                    evidence=sum(r['fallback'] is None for r in _pa), fallback={},
                    leader_moved=sum(bool(r['leader_moved']) for r in _pa),
                    old_promoted=sum(r['old_promote'] for r in _pa), new_promoted=sum(r['new_promote'] for r in _pa),
                    changed=sum(r['changed'] for r in _pa),
                    true_to_false=sum(r['old_promote'] and not r['new_promote'] for r in _pa),
                    false_to_true=sum(r['new_promote'] and not r['old_promote'] for r in _pa))
for _r in _pa:
    if _r['fallback'] is not None:
        PC_CAND_GATE['fallback'][_r['fallback']] = PC_CAND_GATE['fallback'].get(_r['fallback'], 0) + 1
try:                                     # доказательства лидера у всех списков после ICE/GL, untouched тоже: на коммите
    _pl = [p for p in (PC.get(m) for m in te.molecule_id.unique()) if p and p.get('pc')]   # подходящих нет, списки есть
    PC_CAND_GATE['lists'] = len(_pl)
    PC_CAND_GATE['lists_evidence'] = sum(candidate_promotion_evidence(p)[0] is not None for p in _pl)
except Exception as e:
    print('PC-CAND-GATE: list evidence count failed (log only):', repr(e), flush=True)
print(f"PC-CAND-GATE: lists with leader evidence {PC_CAND_GATE['lists_evidence']} of {PC_CAND_GATE['lists']} (all "
      "PubChem lists after ICE/GL, untouched included)", flush=True)
print(f"PC-CAND-GATE: eligible {PC_CAND_GATE['eligible']} | leader evidence {PC_CAND_GATE['evidence']} (leader moved by "
      f"ICE/GL {PC_CAND_GATE['leader_moved']}) | fallback to the channel gate {sum(PC_CAND_GATE['fallback'].values())} "
      f"{PC_CAND_GATE['fallback']} | promoted old {PC_CAND_GATE['old_promoted']} -> new {PC_CAND_GATE['new_promoted']} | "
      f"decisions changed {PC_CAND_GATE['changed']} (True->False {PC_CAND_GATE['true_to_false']}, False->True "
      f"{PC_CAND_GATE['false_to_true']})", flush=True)
if (PC_CAND_GATE['lists'] and not PC_CAND_GATE['lists_evidence']) or (PC_CAND_GATE['eligible']
                                                                       and not PC_CAND_GATE['evidence']):
    print('PC-CAND-GATE WARNING: no leader evidence at all -> the channel gate everywhere (runner without '
          'promotion_evidence?)', flush=True)
try:
    pd.DataFrame(_pa, columns=['molecule_id', 'leader_key', 'leader_smiles', 'original_S', 'original_pop', 'channel_rel',
                               'candidate_S', 'candidate_pop', 'candidate_rel', 'old_promote', 'new_promote', 'changed',
                               'fallback', 'leader_moved']).to_csv('pubchem_promotion_audit.csv', index=False)
except Exception as e:
    print('PC-CAND-GATE: pubchem_promotion_audit.csv not written (log only):', repr(e), flush=True)
"""
PCG_MANIFEST_ADD = "               pc_cand_gate=PC_CAND_GATE,   # PC-CAND-GATE (kratosyan): решения гейта pc465 и откаты\n"
PCG_ATTR = """- Candidate-aware PubChem promotion (`--pc-cand-gate`): sanpier (`pubchem-neural025-lb-0-466` V2, run 361467701; earlier
  slug `candidate-aware-pubchem-promotion-0-465`), as repeated by dmitriigluzdov
  (`casmi-26-the-data-behind-spectra-to-structures` V26): probe / runner lines and the rule verbatim; a molecule without
  valid evidence of its leader keeps the channel gate, as in hailonglv `casmi26-v16-candidate-aware-promotion`. They
  declare no licence for these additions; public Kaggle notebooks default to Apache-2.0 (not yet confirmed on the
  notebook pages).
"""

MSNET_CELL = """# MSNET (kratosyan): скоры MSNet для кандидатов слияния → MS_SCORES {{mid: {{SMILES: скор}}}} (свой процесс)
MS_LAM = {lam}
MS_SCORES = {{}}
try:
    _t0 = time.time()
    _mc = {{}}
    for _m, _l in PREFUSION_LISTS.items():
        _mc.setdefault(str(_m), []).extend(s for s in _l if s and s != 'CCO')
    for _m, _e in ENG.items():
        _mc.setdefault(str(_m), []).extend(_e.get('smiles', []))
    json.dump({{m: list(dict.fromkeys(v)) for m, v in _mc.items()}}, open('/kaggle/working/ms_cands.json', 'w'))
    _pkg = sorted({{os.path.dirname(p) for p in glob.glob('/kaggle/input/**/msnet_infer.py', recursive=True)
                   if 'casmi-code-gnn' in p}}, key=len)
    _mdl = sorted({{os.path.dirname(p) for p in glob.glob('/kaggle/input/**/msnet_f0.pt', recursive=True)
                   if 'casmi-msnet-models' in p}}, key=len)
    assert _pkg and _mdl, (_pkg, _mdl)
    os.makedirs('/tmp/ms_code', exist_ok=True)
    if not os.path.islink('/tmp/ms_code/casmi'):
        os.symlink(_pkg[0], '/tmp/ms_code/casmi')
    _r = subprocess.run([sys.executable, '-m', 'casmi.msnet_infer', '--models', _mdl[0], '--test',
                         os.path.join(COMP, 'test.parquet'), '--cands', '/kaggle/working/ms_cands.json',
                         '--out', '/kaggle/working/ms_scores.json', '--jobs', '4'],
                        env=dict(os.environ, PYTHONPATH='/tmp/ms_code'), capture_output=True, text=True, timeout=5400)
    print(_r.stdout[-1500:], _r.stderr[-1500:], flush=True)
    MS_SCORES = json.load(open('/kaggle/working/ms_scores.json'))
    print('ms scores', len(MS_SCORES), f'{{time.time() - _t0:.0f}}s', flush=True)
except Exception as _e:
    print('MSNET FAILED -> without MSNet:', repr(_e), flush=True)
"""
MS_GL_OLD = '''                [{}, gl],
                [scope["ICE_LAM"], scope["GL_LAM"]],
'''
MS_GL_NEW = '''                [{}, gl] + ([scope["MS_SCORES"].get(mid, {})] if ice_fallback and scope.get("MS_LAM") else []),
                [scope["ICE_LAM"], scope["GL_LAM"]] + ([scope["MS_LAM"]] if ice_fallback and scope.get("MS_LAM") else []),
'''


# ---- чистая сборка (docs/compliance-2026-10-15.md) ----------------------------------------------------------------
# --clean отключает: веса без опубликованного кода обучения и всё, что только на них опирается (разд. 2 документа)
E2NOFP_DROP = ["prvsiyan/casmi26-fp-models-v2",       # E2-1: FPNet Engine 2 (подготовка данных не опубликована)
               "prvsiyan/casmi26-ranker-features"]    # E2-2: строки pv-ранкера (сборщик make_ranker3 не опубликован)
CLEAN_DROP = ["ahmedberatozer/casmi26-fpnet-full1",   # E1-1: банк FPNet Engine 1
              "ahmedberatozer/casmi26-v4b-models",    # E1-2…E1-6: FPNet A/B/D, ranker_v4b, fragnet (+ код MIT)
              "ahmedberatozer/casmi26-v3-models",     # PC-1, E1-15: FPNet A+B PubChem-канала, ranker v3.6
              "hengck23/hengck23-dreams-enveda-casmi26",   # E2-6: хвост DreaMS (ячейка финального прохода)
              "eveliaveldrine/rdkit-wheels",          # SIM-6: не грузится (колесо ICEBERG берётся из casmi26-iceberg)
              ] + E2NOFP_DROP + ZOLI_DATASETS         # WP10: zoli800 из финалов исключён
# --drop-unused (c-линия без --clean, вместе с --e2-nofp): подключены в E006, но ноутбук их не читает
UNUSED_DROP = ["hengck23/hengck23-dreams-enveda-casmi26",   # E2-6: хвост DreaMS снят (--e2-nofp, drop_dreams_tail)
               "eveliaveldrine/rdkit-wheels"]               # SIM-6: колесо ICEBERG берётся из casmi26-iceberg
# с --pc-ours (в любой сборке): FPNet A+B не нужен, хранилище PubChem — зеркало в датасете dmitriigluzdov
PC_OURS_DROP = ["ahmedberatozer/casmi26-v3-models",   # PC-1: FPNet A+B (+ ranker_0.pkl — только якорь пути V3MOD)
                "ahmedberatozer/casmi26-pubchem-tier"]   # PC-3: структуры PubChem (find PC_DIR → зеркало)
# allowlist --clean: только данные, официальные чекпойнты MassSpecGym и наш код/веса; всё прочее — ошибка сборки
CLEAN_ALLOWED = [
    "ahmedberatozer/casmi26-v2-pool",                 # E1-12: пул train.parquet + COCONUT, детерминированные таблицы
    "ahmedberatozer/casmi26-iceberg",                 # SIM-1: ICEBERG msg_all (ms-pred, MIT) + колёса окружения
    "ahmedberatozer/casmi26-glacier",                 # SIM-2: GLACIER MSG (ms-pred, MIT)
    "ahmedberatozer/casmi26-pubchem-tier",            # PC-3: структуры PubChem (данные; без --pc-ours)
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",   # PC-4, E1-13: популярность PubChem (build_pop.py в датасете)
    "prvsiyan/coconut-casmi26-candidates",            # E2-7: COCONUT (CC BY 4.0)
    "prvsiyan/chebi-lipidmaps-casmi26",               # E2-8: ChEBI + LIPID MAPS
    "megayak/casmi26-simulated-ranker-rows",          # E2-4: nofp-строки «нашего ранкера» Engine 2 (без признаков моделей)
    "metric/rdkit-2026-3-3-wheel",                    # E1-16: RDKit скорера
    "{user}/casmi-code", "{user}/casmi-artifacts", "{user}/casmi-static", "{user}/rdkit-wheel",   # OURS (наш код и веса)
    "{user}/casmi-e1-code",                           # WP0: MIT-код ahmedberatozer (casmi) отдельно от его весов
    "{user}/casmi-e1fpnet-code",                      # --pc-e1: MIT-порт casmi/e1 (fpnet, chem, spectra) + наш цикл
    "{user}/casmi-pseudo",                            # --pseudo: псевдотест MassBank
    "{user}/casmi-glr",                               # --own-gl: свой раннер GLACIER (MIT; docs/own-glacier-runner.md)
    "{user}/casmi-icr",                               # --own-ice: свой раннер ICEBERG (MIT; docs/icr-design.md)
    "sergiomalv/casmi-chebi-lmsd-structures",         # E2-8 (--bio-src sergiomalv): ChEBI + LIPID MAPS вместо prvsiyan
]
# код, которого в чистой сборке быть не должно (загрузка недопустимых весов); проверяется после всех патчей
CLEAN_FORBIDDEN = ["find('casmi26-v4b-models", "find('casmi26-v3-models", "casmi26-fpnet-full1/", "import v1engine",
                   "casmi26-v4b-models/", "casmi26-v3-models/",   # пути внутрь датасетов весов (glob, find, join)
                   "MAN[", "'casmi26-fp-models-v2' in p", "E.find('rank_train.npz')", "fit_pv_rankers(pv_rank_path)",
                   "dreams_np_mass.npy", "V3MOD", "V4MOD", "_zoli_run",
                   # megayak/casmi26-simulated-ranker-rows в allowlist ради nofp-строк, но в нём же лежат строки,
                   # посчитанные FPNet megayak (fppair — PairTail, E2-3; fp16k), и сами веса ours_fpnet_*.pt (R9)
                   "sim_rank_rows_fppair", "sim_rank_rows_fp16k", "ours_fpnet",
                   "'/kaggle/working/pc_runner.py'"]   # PubChem-канал v3 (FPNet A+B, PC-1); --pc-ours — свой раннер

# яч. 7 (настройка): без путей и MANIFEST v4b/v3
C7_V_OLD = r"""V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))
V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
"""
C7_V_NEW = ("# CLEAN (kratosyan): без ahmedberatozer v4b / v3 / fpnet-full1 — их веса без кода обучения "
            "(docs/compliance-2026-10-15.md)\n")
C7_MAN_OLD = r"""MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
bad = []
for rel, h in sorted(MAN['files'].items()):
    p = os.path.join(V4CODE, rel[len('code/'):]) if rel.startswith('code/') else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f'dataset files differ from MANIFEST.json: {bad}'
print('V4CODE', V4CODE, '\nV4MOD', V4MOD, '\nV3CODE', V3CODE, '\nPOOL', POOL_DIR, '\nPC', PC_DIR, '\nCOMP', COMP)
print(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}", f'{time.time()-T0:.0f}s')
"""
C7_MAN_NEW = "print('CLEAN: POOL', POOL_DIR, '| PC', PC_DIR, '| COMP', COMP, f'{time.time()-T0:.0f}s')\n"
# яч. 7: строки истории v4f…v4n описывают отключённые веса (банк fpnet_full1, FPNet A, fe_v4, ранкер) — в чистой сборке
# вместо них одна строка о том, что не грузится
C7_DOC_OLD = """'''CASMI26 v4n = v4i + ICE_LAM = GL_LAM = 1.0 (v4l, LB 0.380) + engine FP bank fpnet_full1 (v4m, LB 0.378)'''
'''CASMI26 v4i = v4h + PubChem-only channel pass-1 depth N1 1000 -> 5000 (recall; gate/slots unchanged)'''
'''CASMI26 v4h = v4g + GLACIER third re-scoring term: z(ranker) + 0.5 z(ICEBERG) + 0.5 z(GLACIER) (casmi26-glacier)'''
'''casmi26 v28 = v17 + pool popularity re-rank of the base list (mu 0.15, mode A); v17 = Ahmed v4g + popularity prior in the PubChem list (see make_v17.py)'''
'''CASMI26 v4f = v4b (FPNet A engine bank, LB 0.354) + ICEBERG post-ranker isomer re-scoring = the v3.6 model (v1 engine + FPNet A + moderate generation + gated PubChem channel, LB 0.358)'''
'''+ fe_v4 feature families computed on the SAME v1 engine run (derivation evidence / class-3 priors, fragmentation 2.0,'''
'''analog-structure relations, DreamsFP views) + a ranker retrained on the v1-engine simulation sim1x with them.'''
'''Built by work/analysis/fe_v4/build_v4v1.py -- edit there.'''
"""
C7_DOC_NEW = ("'''Setup of the v4n notebook (ahmedberatozer lineage). CLEAN build (kratosyan): engine 1 (FPNet bank, feature "
              "families, ranker) and the v3 PubChem FPNet are not loaded; only paths, the RDKit wheel and constants.'''\n")

# тексты для людей (яч. 3, 5, 6, 11, 23): в чистой сборке не описывать отключённое как работающее
SETUP_DOC_MARK = "'''## 1. Setup"
SETUP_DOC = """'''## 1. Setup

Locates every dataset and installs the competition's RDKit wheel. Clean build: the ahmedberatozer v4b / v3 model packages
are not attached, so there is no manifest check. The popularity-prior parameters of the PubChem channel (`POP_LAM = 0.25`,
`POP_UNION = 200`) are still set__PC_OFF__.
'''
"""
ENG_DOC_OLD = [
    ("'''## 3. Engine 2: two-ranker engine (BIO + AFIX)\n", "'''## 3. Engine 2: BIO + AFIX engine without fingerprint models\n"),
    ("analog propagation, prvsiyan's fingerprint models and MetFrag-lite fragment matching.\n",
     "analog propagation and MetFrag-lite fragment matching. prvsiyan's fingerprint models are off in this build (their "
     "feature columns are zero).\n"),
    ("- **Ranking** blends two gradient-boosted rankers.\n",
     "- **Ranking** uses one gradient-boosted ranker, trained in the notebook on megayak's simulated rows without "
     "fingerprint features (`sim_rank_rows_nofp.npz`); prvsiyan's ranker on `rank_train.npz` is off.\n"),
]
PC_MERGE_DOC = """'''## 8. Gated PubChem merge: a no-op in this clean build

The PubChem-only channel is off (`PC = {}`), so every base list is kept as it is; the cell still writes `submission.csv`
and `run_manifest.json`.
'''
"""
V11_DREAMS_OLD = "and mass-compatible DreaMS candidates into vacant slots;"
V11_DREAMS_NEW = "and mass-compatible DreaMS candidates into vacant slots (the DreaMS tail is removed in this fork);"
CREDITS_MARK = "'''Credits & Attribution\n"
CREDITS_E1 = ("@ahmedberatozer — engine, ranker, pool, PubChem, full FPNet and simulator packages: https://www.kaggle.com/ahmedberatozer\n",
              "@ahmedberatozer — engine, ranker, pool, PubChem, full FPNet and simulator packages: https://www.kaggle.com/ahmedberatozer"
              " (this fork does not run his engine 1, its ranker or its FPNet bank__PC_FP__)\n")
CREDITS_PV = ("@prvsiyan — analog propagation, spectral matching and fingerprint models: https://www.kaggle.com/code/prvsiyan/"
              "analog-propagation-casmi-2026-baseline\n",
              "@prvsiyan — analog propagation, spectral matching and fingerprint models: https://www.kaggle.com/code/prvsiyan/"
              "analog-propagation-casmi-2026-baseline (his fingerprint models and ranker rows are not used in this fork)\n")
CREDITS_DREAMS = ("@hengck23 — inherited hengck23-dreams-enveda-casmi26 structural candidate resource: https://www.kaggle.com/hengck23\n",
                  "@hengck23 — inherited hengck23-dreams-enveda-casmi26 structural candidate resource: https://www.kaggle.com/hengck23"
                  " (removed in this fork)\n")
CREDITS_MORE = ("ChEBI/LIPID MAPS and COCONUT resources remain credited in inherited code and input metadata.\n",
                "ChEBI/LIPID MAPS and COCONUT resources remain credited in inherited code and input metadata.\n"
                "Fork additions (kratosyan): the full attribution of this fork (ms-pred, ICEBERG, GLACIER, MassSpecGym, data "
                "sources and reused code) is in the first cell.\n")

# яч. 14–15 (PubChem-канал) при --clean без --pc-ours
PC_OFF_DOC = """'''## 4. PubChem-only channel: off in this clean build

The FPNet A+B models of this channel have no published training code, so the channel is not run (`PC = {}`): the gate keeps
every base list, and the simulator input is the base list plus engine 2.
'''
"""
PC_OFF_CELL = """# PC-OFF (kratosyan): PubChem-канал выключен — FPNet A+B (ahmedberatozer/casmi26-v3-models) без кода обучения
# (docs/compliance-2026-10-15.md, PC-1); канал на нашей FPNet — флаг --pc-ours (WP4). Дальше E006 видит PC = {}.
PC = {}
print('PC-OFF: PubChem channel disabled (no reproducible FPNet A+B)', f'{time.time()-T0:.0f}s', flush=True)
"""
PC_OFF_SMOKE_OLD = "        assert all(eng[mid]['smiles'] and pc.get(mid, {}).get('pc') for mid in processed)\n"
PC_OFF_SMOKE_NEW = "        assert all(eng[mid]['smiles'] for mid in processed)   # PC-OFF (kratosyan): PubChem-канала нет\n"

# ---- --pc-ours (WP4): PubChem-канал на нашей FPNet вместо pc_runner с FPNet A+B ahmedberatozer (casmi26-v3-models)
# Наш раннер (scripts/pc_channel_runner.py + src/casmi/pubchem_channel.py) встраивается литералами на момент сборки, поверх
# пакета из kratosyan/casmi-code (ноутбук не зависит от того, обновлён ли датасет кода). Выход — тот же pc_lists.json
# {mid: {pc, pc_fz, pc_keys, fz_top, S, top_pop, best_pool_fz, target}}: гейт и слияние E006 дальше не меняются, кроме
# двух порогов в единицах f·z (REL_TH — агрессивные слоты, PC_REL_PROMO — продвижение топ-1 по rel; в E006 600 и 250).
# Хранилище PubChem — зеркало casmi26-pubchem-tier/ в датасете dmitriigluzdov (данные), сам tier и v3 не подключаются.
# Пороги без калибровки — ПРЕДВАРИТЕЛЬНЫЕ, до калибровки на псевдотесте (python -m casmi.pubchem_channel calibrate по
# pc_lists.diag.json прогона --pseudo и дампу A+B → --pc-calib): числа c10 (REL_TH 600, продвижение rel > 150) как есть,
# но в сырых единицах f·z нашей FPNet (Morgan-2048, одна усреднённая модель). Шкала не измерена; ожидаем её в разы мельче
# шкалы A+B (10 226 бит), тогда агрессивные слоты и продвижение по rel почти не срабатывают и гейт сводится к мягким слотам
# + продвижению по S и популярности (S — z-оценка, от масштаба не зависит). Число сработавших — merge stats в логе.
PC_OURS_REL_TH, PC_OURS_REL_PROMO = 600.0, 150.0
PC_OURS_DEADLINE, PC_OURS_WORKERS, PC_OURS_GRACE = 10800, 4, 900   # с на списки (--deadline), процессы окон, запас
PC_OURS_V3_OLD = """V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
"""
PC_OURS_V3_NEW = "# PC-OURS (kratosyan): без ahmedberatozer/casmi26-v3-models — PubChem-канал на нашей FPNet\n"
PC_OURS_V3_PRINT = ("'\\nV3CODE', V3CODE, ", "")
PC_OURS_TH_OLD = "LIB_TAU, REL_TH = 0.9, 600.0\n"
PC_OURS_TH_NEW = ("LIB_TAU = 0.9   # PC-OURS (kratosyan): REL_TH — в ячейке PubChem-канала, в шкале нашей FPNet "
                  "(E006: 600.0)\n")
PC_OURS_PROMO_NEW = "or (rel > PC_REL_PROMO):  # PC-OURS (kratosyan): E006 250.0"   # константа — в ячейке канала
PC_OURS_MANIFEST_AT = "               ice_n_scored=_ice_n, gl_n_scored=_gl_n,\n"
PC_OURS_MANIFEST_ADD = "               pc_ours=PC_OURS_INFO,   # PC-OURS (kratosyan): пороги, калибровка, итог\n"
PSEUDO_DUMP_PC_OLD = "                         OURS_GAP_BETA=globals().get('OURS_GAP_BETA')),\n"
PSEUDO_DUMP_PC_NEW = ("                         OURS_GAP_BETA=globals().get('OURS_GAP_BETA'),\n"
                      "                         REL_TH=REL_TH, PC_REL_PROMO=PC_REL_PROMO, PC_OURS=PC_OURS_INFO),\n")
PC_OURS_DOC = """'''## 4. PubChem-only channel on our FPNet, with a popularity prior

This channel searches the PubChem structures that are not in the main candidate pool (about 105 million; the copy of
ahmedberatozer's `casmi26-pubchem-tier` inside dmitriigluzdov's popularity dataset). The spectrum fit f·z comes from our
FPNet (`fpnet_f0..f3` in kratosyan/casmi-artifacts: Morgan radius 2, 2048 bits, trained with our own code); the list
follows E006's runner: score = z(f·z) + 0.25 · (log(1 + #PubChem substances) + log(1 + #PubMed papers)) over the 5000
best structures by f·z plus the 200 most documented ones in the mass window. The gate thresholds of the merge (`REL_TH`,
`PC_REL_PROMO`) are set in the next cell, in this channel's scale: __STATUS__.
'''
"""
PC_OURS_MERGE_DOC = """'''## 8. Gated PubChem merge

E006's gate, unchanged except two thresholds. PubChem-only candidates are merged only without a strong library match
(`lib_max < LIB_TAU`). If the best PubChem structure fits the spectrum better than the best pool candidate by more than
`REL_TH` (rel = fz_top - best_pool_fz), they take slots 2, 4, 6, 8 and 10, otherwise slots 4, 8, 12, 16 and 20. The top
PubChem structure leads when rel > `PC_REL_PROMO`, or when its score S > 6 and its popularity >= 5. The thresholds are set
in the PubChem-channel cell: __STATUS__.
'''
"""
PC_OURS_CELL = r"""# PC-OURS (kratosyan): PubChem-канал на нашей FPNet (WP4, docs/compliance-2026-10-15.md) вместо pc_runner
# с FPNet A+B ahmedberatozer (casmi26-v3-models: нет кода обучения, PC-1). Раннер — scripts/pc_channel_runner.py + casmi/
# pubchem_channel.py (встроены на момент сборки поверх пакета из kratosyan/casmi-code; алгоритм списка переписан по образцу
# pc_runner / probe_core2 + V17 E006 — canqiang, Apache-2.0; ядро зонда — ahmedberatozer, MIT) в своём процессе. Выход тот
# же: pc_lists.json {mid: {pc, pc_fz, pc_keys, fz_top, S, top_pop, best_pool_fz, target}} (+ pc_lists.diag.json — сырые
# f·z для калибровки). Входы: fpnet_f*.pt из kratosyan/casmi-artifacts, хранилище PC_DIR (зеркало casmi26-pubchem-tier в
# dmitriigluzdov), популярность CASMI_POP_DIR, пул POOL_DIR (данные).
import shutil, signal
PC_OURS_MODULE = __MODULE__
PC_OURS_RUNNER = __RUNNER__
PC_OURS_CALIB = __CALIB__   # pc_calib.json (python -m casmi.pubchem_channel calibrate); None — сырые f·z
PC_OURS_TAUT_TOP, PC_OURS_DEADLINE, PC_OURS_WORKERS = __TAUT_TOP__, __DEADLINE__, __WORKERS__
# пороги гейта слияния (ячейка «gated PubChem merge») в шкале этого канала: REL_TH — агрессивные слоты (E006 600),
# PC_REL_PROMO — продвижение топ-1 PubChem по rel = fz_top − best_pool_fz (E006 250, c10 150)
REL_TH, PC_REL_PROMO = __REL_TH__, __REL_PROMO__
PC_OURS_INFO = dict(rel_th=REL_TH, rel_promo=PC_REL_PROMO, calibrated=PC_OURS_CALIB is not None, status=__STATUS__,
                    taut_top=PC_OURS_TAUT_TOP, deadline=PC_OURS_DEADLINE)
print('PC-OURS: REL_TH', REL_TH, '| PC_REL_PROMO', PC_REL_PROMO, '|', PC_OURS_INFO['status'], flush=True)
PC = {}
try:
    _t0 = time.time()
    def _pc_ds(slug):
        _h = [h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
              for h in glob.glob(pat.format(s=slug)) if os.path.isdir(h)]
        assert _h, ('PC-OURS: нет датасета', slug)
        return sorted(_h, key=len)[0]
    _pkg = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(_pc_ds('casmi-code'), '**', 'pipeline.py'),
                                                          recursive=True)
                   if os.path.exists(os.path.join(os.path.dirname(p), 'fpnet_model.py'))}, key=len)
    _mdl = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(_pc_ds('casmi-artifacts'), '**', 'fpnet_f0.pt'),
                                                          recursive=True)}, key=len)
    assert _pkg and _mdl, ('PC-OURS: нет пакета casmi или fpnet_f0.pt', _pkg, _mdl)
    assert 'popularity-prior' in PC_DIR, ('PC-OURS: хранилище PubChem не из зеркала dmitriigluzdov', PC_DIR)
    _cd = '/kaggle/working/pc_ours_code'            # пакет casmi: ссылки на файлы casmi-code + встроенный модуль канала
    shutil.rmtree(_cd, ignore_errors=True)
    os.makedirs(os.path.join(_cd, 'casmi'))
    for _f in os.listdir(_pkg[0]):
        if _f not in ('__pycache__', 'pubchem_channel.py'):
            os.symlink(os.path.join(_pkg[0], _f), os.path.join(_cd, 'casmi', _f))
    open(os.path.join(_cd, 'casmi', 'pubchem_channel.py'), 'w').write(PC_OURS_MODULE)
    open('/kaggle/working/pc_channel_runner.py', 'w').write(PC_OURS_RUNNER)
    _cmd = [sys.executable, '/kaggle/working/pc_channel_runner.py', '--code', _cd,
            '--test', os.path.join(COMP, 'test.parquet'), '--out', '/kaggle/working/pc_lists.json',
            '--models', _mdl[0], '--pool-meta', os.path.join(POOL_DIR, 'pool_meta.parquet'), '--pc-dir', PC_DIR,
            '--pop-dir', os.environ['CASMI_POP_DIR'], '--pop-lam', str(POP_LAM), '--pop-union', str(POP_UNION),
            '--workers', str(PC_OURS_WORKERS), '--deadline', str(PC_OURS_DEADLINE), '--k', '25',
            '--taut-top', str(PC_OURS_TAUT_TOP)]
    if PC_OURS_CALIB is not None:                  # калибровка подобрана при других настройках — раннер падает
        open('/kaggle/working/pc_calib.json', 'w').write(PC_OURS_CALIB)
        _cmd += ['--calib', '/kaggle/working/pc_calib.json', '--strict-calib']
    print('PC-OURS $', ' '.join(_cmd[1:]), flush=True)
    with open('/kaggle/working/pc_channel.log', 'w') as _lf:   # своя группа процессов: по сроку — вместе с обработчиками
        _p = subprocess.Popen(_cmd, stdout=_lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            _rc = _p.wait(timeout=PC_OURS_DEADLINE + __GRACE__)
        except subprocess.TimeoutExpired:
            os.killpg(_p.pid, signal.SIGKILL); _p.wait(); _rc = 'killed after timeout'
    print(open('/kaggle/working/pc_channel.log').read()[-3000:], flush=True)
    assert _rc == 0, ('PC-OURS: раннер', _rc)
    PC = json.load(open('/kaggle/working/pc_lists.json'))
    PC_OURS_INFO.update(n_lists=len(PC), n_nonempty=sum(bool(v.get('pc')) for v in PC.values()),
                        secs=round(time.time() - _t0))
    if not IS_RERUN:                               # коммит: у всех молекул smoke непустой список (как assert наблюдателя)
        _sm = sorted(set(pd.read_parquet(os.path.join(COMP, 'test.parquet'),
                                         columns=['molecule_id']).molecule_id.astype(str)))
        assert all(PC.get(m, {}).get('pc') for m in _sm), ('PC-OURS: пустые списки на коммите',
                                                           [m for m in _sm if not PC.get(m, {}).get('pc')])
except Exception as e:
    if not IS_RERUN:                               # коммит: поломка канала роняет ноутбук сразу
        raise
    PC = {}
    print('PUBCHEM CHANNEL FAILED -> base lists only:', repr(e))
print('PC-OURS:', json.dumps(PC_OURS_INFO, default=str), flush=True)
print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')
"""
PC_OURS_STATUS_RAW = ("PROVISIONAL, not calibrated: raw f·z units of our FPNet (casmi.pubchem_channel calibrate on the "
                      "pseudo-test is pending)")

# ---- --pc-e1 (план B WP4): PubChem-канал E006 как есть (pc_runner + probe_core2 + V17_PATCH — публичный код: ядро зонда
# и раннер — ahmedberatozer, MIT; V17 и ячейка — canqiang E006, Apache-2.0) на нашей паре FPNet архитектуры v3/full1
# (WP6: S0 и S1, наш цикл casmi.e1.train, только train.parquet) вместо FPNet A+B ahmedberatozer (casmi26-v3-models, PC-1).
# Раннер грузит casmi (fpnet.ModelBank, chem, spectra.merge_spectra) из V3CODE и ровно два fpnet_*.pt из V3MOD — обе
# переменные задаёт ячейка PC-E1 перед ячейкой канала: V3CODE — пакет casmi из ссылок на модули MIT-порта
# (kratosyan/casmi-e1fpnet-code, там они — casmi/e1/*.py; fpnet делает `from . import chem` — та же раскладка, что в v3),
# V3MOD — две ссылки на модели из выходов кернелов. Пороги гейта — E006: та же архитектура и те же 10 226 бит.
PC_E1_KERNELS = ("casmi-e1fpnet-hs0", "casmi-e1fpnet-s1")    # по умолчанию: слот i ← выход кернела i
PC_E1_MODELS = ("S0/fpnet_S0.pt", "S1/fpnet_S1.pt")          # слот i (fpnet_i.pt) ← этот файл выхода кернела i
PC_E1_CODE = "casmi-e1fpnet-code"                            # MIT-порт (prepare_kaggle_e1fpnet.py --code)
PC_E1_DROP = ["ahmedberatozer/casmi26-v3-models"]            # PC-1: FPNet A+B (+ код v3; ranker_0.pkl — якорь V3MOD)
PC_E1_TOKENS = ("V3MOD", "'/kaggle/working/pc_runner.py'")   # из CLEAN_FORBIDDEN, законные при --pc-e1 (V3MOD — наш)
PC_E1_MARK = "# PC-E1 (kratosyan): план B WP4"
PC_E1_CELL = r"""# PC-E1 (kratosyan): план B WP4 (docs/compliance-2026-10-15.md) — PubChem-канал E006 как есть (следующая ячейка:
# pc_runner, probe_core2 и V17_PATCH дословно) на нашей паре FPNet той же архитектуры вместо FPNet A+B ahmedberatozer
# (casmi26-v3-models: кода обучения нет, PC-1; не подключён). fpnet_0.pt / fpnet_1.pt — модели S0 / S1 из выходов наших
# кернелов обучения (casmi.e1.train: наш цикл, только train.parquet); пакет casmi раннера (fpnet.ModelBank, chem,
# spectra.merge_spectra) — наш MIT-порт кода ahmedberatozer (kratosyan/casmi-e1fpnet-code: casmi/e1 +
# LICENSE-MIT-ahmedberatozer.txt); там модули лежат под casmi.e1, здесь — ссылки на них в каталоге-пакете casmi.
# Ячейка задаёт те же аргументы раннера, что E006: V3CODE (каталог с пакетом casmi) и V3MOD (ровно два fpnet_*.pt).
# assert вне try: нет модели, лишний fpnet_*.pt или casmi не из порта — ноутбук падает (на скрытом прогоне входы те же,
# что на коммите). Пороги гейта — E006 (REL_TH — ячейка настройки, продвижение по rel — ячейка слияния): та же
# архитектура и те же 10 226 бит — та же шкала f·z.
import shutil
PC_E1_KERNELS, PC_E1_MODELS, PC_E1_CODE = __KERNELS__, __MODELS__, __CODE__
PC_E1_DIR = '/kaggle/working/pc_e1'
def _pc_e1_input(slug):
    '''Каталог датасета / выхода кернела slug в /kaggle/input (обе раскладки путей Kaggle); нет — assert.'''
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=slug)) if os.path.isdir(h)}, key=len)
    assert _h, ('PC-E1: не подключён', slug)
    return _h[0]
_v3 = [h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
       for h in glob.glob(pat.format(s='casmi26-v3-models'))]
assert not _v3, ('PC-E1: подключён casmi26-v3-models (FPNet A+B без кода обучения)', _v3)
_e1 = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(_pc_e1_input(PC_E1_CODE), '**', 'e1', 'fpnet.py'),
                                                     recursive=True)
              if all(os.path.isfile(os.path.join(os.path.dirname(p), f))
                     for f in ('chem.py', 'spectra.py', 'LICENSE-MIT-ahmedberatozer.txt'))})
assert len(_e1) == 1, ('PC-E1: MIT-порт casmi/e1 не найден или найден не один', _e1)
_e1 = _e1[0]
shutil.rmtree(PC_E1_DIR, ignore_errors=True)        # заново: в V3MOD не должно остаться чужих fpnet_*.pt
V3CODE, V3MOD = os.path.join(PC_E1_DIR, 'code'), os.path.join(PC_E1_DIR, 'models')
os.makedirs(os.path.join(V3CODE, 'casmi'))
os.makedirs(V3MOD)
with open(os.path.join(V3CODE, 'casmi', '__init__.py'), 'w') as _f:
    _f.write('# PC-E1 (kratosyan): fpnet / chem / spectra — ссылки на MIT-порт (kratosyan/casmi-e1fpnet-code)\n')
for _m in ('fpnet.py', 'chem.py', 'spectra.py'):
    os.symlink(os.path.join(_e1, _m), os.path.join(V3CODE, 'casmi', _m))
PC_E1_INFO = dict(code=_e1, rel_th=REL_TH, rel_promo=__REL_PROMO__, models={})
for _i, (_slug, _rel) in enumerate(zip(PC_E1_KERNELS, PC_E1_MODELS)):
    _hits = glob.glob(os.path.join(_pc_e1_input(_slug), '**', _rel), recursive=True)
    assert len(_hits) == 1 and os.path.isfile(_hits[0]), ('PC-E1: модель', _slug, _rel, _hits)
    os.symlink(_hits[0], os.path.join(V3MOD, f'fpnet_{_i}.pt'))
    PC_E1_INFO['models'][f'fpnet_{_i}.pt'] = dict(kernel=_slug, file=_rel, sha256=sha256(_hits[0]))
_vis = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))   # ровно то, что увидит glob раннера
assert sorted(os.listdir(V3MOD)) == ['fpnet_0.pt', 'fpnet_1.pt'] == [os.path.basename(p) for p in _vis], \
    ('PC-E1: в V3MOD не ровно две модели', os.listdir(V3MOD))
assert all(os.path.islink(p) and os.path.isfile(p) for p in _vis), ('PC-E1: битая ссылка', _vis)
assert len({m['sha256'] for m in PC_E1_INFO['models'].values()}) == 2, ('PC-E1: fpnet_0 и fpnet_1 — один файл', PC_E1_INFO)
_bad = {}                                            # find() E006 берёт самый короткий путь — не в наших входах (§3.3 п. 4)
for _n, _d in (('POOL_DIR', POOL_DIR), ('PC_DIR', PC_DIR), ('CASMI_POP_DIR', os.environ.get('CASMI_POP_DIR', ''))):
    for _s in (PC_E1_CODE,) + tuple(PC_E1_KERNELS):
        _r = os.path.realpath(_pc_e1_input(_s))
        if os.path.realpath(_d) == _r or os.path.realpath(_d).startswith(_r + os.sep):
            _bad[_n] = _d
assert not _bad, ('PC-E1: find() взял данные из наших входов e1fpnet', _bad)
_PC_E1_CHECK = '''import os, sys
sys.path[:0] = [sys.argv[2], sys.argv[1]]          # как в pc_runner: каталог скрипта (/kaggle/working), затем V3CODE
from casmi import chem, fpnet
from casmi.spectra import merge_spectra
assert callable(fpnet.ModelBank) and callable(fpnet.prep_peaks) and callable(chem.score_key) and callable(merge_spectra)
print(*[os.path.realpath(m.__file__) for m in (fpnet, chem, sys.modules[merge_spectra.__module__])], sep='\\n')
'''
_r = subprocess.run([sys.executable, '-c', _PC_E1_CHECK, V3CODE, '/kaggle/working'], capture_output=True, text=True,
                    cwd='/kaggle/working', timeout=900)
_want = [os.path.realpath(os.path.join(_e1, _m)) for _m in ('fpnet.py', 'chem.py', 'spectra.py')]
assert _r.returncode == 0 and _r.stdout.splitlines()[-3:] == _want, \
    ('PC-E1: casmi раннера не из порта', _r.stdout[-1500:], _r.stderr[-1500:])
PC_E1_INFO['code_sha256'] = {os.path.basename(p): sha256(p) for p in _want}
print('PC-E1: V3CODE', V3CODE, '->', _e1, '| V3MOD', V3MOD, json.dumps(PC_E1_INFO['models']), f'{time.time()-T0:.0f}s',
      flush=True)
"""
PC_E1_DOC_OLD = ("'''PubChem-only channel in its own process (S1 code snapshot + FPNet A+B of casmi26-v3-models) -- "
                 "identical to v3.6'''\n")
PC_E1_DOC_NEW = ("'''PubChem-only channel in its own process -- E006 code, unchanged; PC-E1 (kratosyan): V3CODE / V3MOD = "
                 "our MIT port of the casmi modules and our FPNet pair S0 + S1 (previous cell)'''\n")
# без --clean (там это делает C7_V_OLD): пути v3 из ячейки настройки — их задаёт ячейка PC-E1
PC_E1_V3_NEW = "# PC-E1 (kratosyan): без ahmedberatozer/casmi26-v3-models — V3CODE / V3MOD задаёт ячейка PubChem-канала\n"
PC_E1_MANIFEST_ADD = "               pc_e1=PC_E1_INFO,   # PC-E1 (kratosyan): модели S0 / S1 (sha256), MIT-порт, пороги\n"
PSEUDO_DUMP_PC_E1_NEW = ("                         OURS_GAP_BETA=globals().get('OURS_GAP_BETA'),\n"
                         "                         REL_TH=REL_TH, PC_E1=PC_E1_INFO),\n")

# яч. 16–20 (Engine 1) при --no-e1: описание, общие импорты + локальный chem, заглушка, описание, BASE
NO_E1_DOC = """'''## 5. Engine 1: off in this build

Ahmed Berat Özer's v4n engine (FPNet bank fpnet_full1, feature families, ranker_v4b) is not run: its weights have no
published training code. This cell keeps only shared imports and a local metric key / neutral mass helper.
'''
"""
NO_E1_SHIM = r"""'''NO-E1 (kratosyan): Engine 1 (ahmedberatozer v4n: банк fpnet_full1, FPNet A/B/D, fragnet, ranker_v4b) выключен —
у весов нет опубликованного кода обучения (docs/compliance-2026-10-15.md, WP5). Вместо chem из кода ahmedberatozer —
локальные ключ метрики и нейтральная масса (наш код: как casmi.metric и casmi.adducts.parse_adduct).'''
import re
import numpy as np, pandas as pd, torch
from functools import lru_cache
from types import SimpleNamespace
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
_KEY_TE = []
@lru_cache(maxsize=None)
def _score_key(smiles):
    '''Ключ слияния: канонический таутомер RDKit → InChIKey → 14 символов. Та же функция, что chem.score_key E006 и
    canon_key Engine 2 (ключи списков сравнимы); стереохимию метрика v14 снимает в metric_identity финального прохода.'''
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    if not _KEY_TE:
        _KEY_TE.append(rdMolStandardize.TautomerEnumerator())
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(_KEY_TE[0].Canonicalize(mol))
        return ik[:14] if ik else None
    except Exception:
        return None
_MONO = {'H': 1.00782503207, 'Li': 7.0160034, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956, 'F': 18.99840322,
         'Na': 22.9897692809, 'P': 30.97376163, 'S': 31.97207100, 'Cl': 34.96885268, 'K': 38.96370668,
         'Ca': 39.9625909, 'Br': 78.9183371, 'I': 126.904473}
_ELECTRON = 0.000548579909
_ADDUCT_RE = re.compile(r'^\[(\d*)M((?:[+-]\d*[A-Z][A-Za-z0-9]*)*)\](\d*)([+-])$')
_GROUP_RE = re.compile(r'([+-])(\d*)([A-Z][A-Za-z0-9]*)')
_TOKEN_RE = re.compile(r'([A-Z][a-z]?)(\d*)')
_ALIASES = {'FA': 'CH2O2', 'HCOO': 'CHO2', 'ACN': 'C2H3N'}
def _group_mass(group):
    group, pos, mass = _ALIASES.get(group, group), 0, 0.0
    for t in _TOKEN_RE.finditer(group):
        if t.start() != pos or t.group(1) not in _MONO:
            return None
        mass += _MONO[t.group(1)] * int(t.group(2) or 1); pos = t.end()
    return mass if pos and pos == len(group) else None
@lru_cache(maxsize=None)
def _adduct_shift(adduct):
    '''Аддукт → (множитель, сдвиг) в смысле M = (m/z − сдвиг) / множитель; не разобран — None.'''
    a = _ADDUCT_RE.match(str(adduct).replace(' ', ''))
    if a is None:
        return None
    n, z = int(a.group(1) or 1), int(a.group(3) or 1) * (1 if a.group(4) == '+' else -1)
    delta = 0.0
    for sign, count, group in _GROUP_RE.findall(a.group(2)):
        gm = _group_mass(group)
        if gm is None:
            return None
        delta += (1 if sign == '+' else -1) * int(count or 1) * gm
    return n / abs(z), (delta - z * _ELECTRON) / abs(z)
def _neutral_mass(mz, adduct):
    mz, out = np.asarray(mz, dtype=np.float64), np.full(len(mz), np.nan)
    for i, a in enumerate(adduct):
        r = _adduct_shift(a)
        if r is not None:
            out[i] = (mz[i] - r[1]) / r[0]
    return out
chem = SimpleNamespace(score_key=_score_key, neutral_mass=_neutral_mass)
print('NO-E1: Engine 1 off; local chem (metric key, neutral mass); device', dev, f'{time.time()-T0:.0f}s', flush=True)
"""
NO_E1_STUB = ("# NO-E1 (kratosyan): ячейка движка v1 (банк FPNet fpnet_full1, V1FE с семействами fe_v4, ranker_v4b) "
              "удалена\n")
NO_E1_BASE_DOC = """'''## 6. Base lists without Engine 1

The base list of each molecule (top 60) is our __MODEL__ list (`BASE_SRC = 'ours'`) or a weighted reciprocal-rank fusion
by metric key of our __MODEL__ list (weight 1.0) and the engine-2 list (weight 0.6): score = sum of weight / (3 + rank)
(`BASE_SRC = 'rrf'`). This build: `BASE_SRC = __BASE_SRC__`. No pool-popularity re-rank.
'''
"""
NO_E1_BASE = r"""'''NO-E1 (kratosyan): базовые списки без Engine 1 — BASE[mid] = (smis, keys, lib_max, scores, forms), топ-TOPN.
BASE_SRC 'ours' — наш список OURS (как v4n в E006: Engine 2 вливается один раз, в ячейках слияния), 'rrf' — взвешенный
RRF по ключу метрики: OURS (1.0) и Engine 2 (BASE_ALPHA), K BASE_KRR; Engine 2 тогда голосует дважды (здесь и в слиянии).
lib_max — библиотечное сходство нашего пайплайна (cos_max из ours_lists_extra.json): шкала не как у Engine 1, гейт LIB_TAU
нужно перекалибровать. POOLPOP выключен: популярность привязана к строкам пула v4n, A4P и так учитывает PMID.'''
BASE_SRC, BASE_ALPHA, BASE_KRR = __BASE_SRC__, 0.6, 3.0
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMFb
from rdkit import Chem as _Chb
@lru_cache(maxsize=None)
def _bform(s):
    try:
        return _CMFb(_Chb.MolFromSmiles(s))
    except Exception:
        return s
def base_fusion(lists, key, offset=3.0, limit=60):
    '''Взвешенный RRF: lists = [(smiles, keys | None, вес)]. Один голос на ключ в списке, ранг — среди уникальных ключей
    списка; представитель ключа — первый встреченный SMILES; равные скоры — в порядке появления.'''
    sc, rep = {}, {}
    for smis, keys, w in lists:
        seen = set()
        for i, s in enumerate(smis):
            if not s:
                continue
            k = (keys[i] if keys is not None and i < len(keys) else None) or key(s)
            if not k or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (offset + len(seen))
            rep.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:limit]
    return [rep[k] for k in order], order, [sc[k] for k in order]
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE, n_err = {}, 0
try:
    OURS_EXTRA = json.load(open('/kaggle/working/ours_lists_extra.json'))
except Exception as _e:
    OURS_EXTRA = {}
    print('NO-E1: ours_lists_extra.json missing -> lib_max 0:', repr(_e), flush=True)
_miss = [str(m) for m, _ in mols if not OURS.get(str(m))]
print('NO-E1: BASE from', BASE_SRC, '| molecules', len(mols), '| without OURS list', len(_miss), _miss[:10], flush=True)
if not IS_RERUN:   # коммит: без нашего списка BASE молча стал бы списком Engine 2 (или пустым) — пусть коммит упадёт
    assert not _miss and all(str(m) in OURS_EXTRA for m, _ in mols), ('NO-E1: OURS не покрыл smoke', _miss)
for gi, (mid, sub) in enumerate(mols):
    smis, keys, lib_max, scs, forms = [], [], 0.0, [], []
    try:
        lists = [(list(OURS.get(str(mid)) or []), None, 1.0)]
        if BASE_SRC == 'rrf':
            _e = ENG.get(str(mid)) or {}
            lists.append((list(_e.get('smiles') or []), list(_e.get('keys') or []), BASE_ALPHA))
        smis, keys, scs = base_fusion(lists, chem.score_key, offset=BASE_KRR, limit=TOPN)
        forms = [_bform(s) for s in smis]
        lib_max = float((OURS_EXTRA.get(str(mid)) or {}).get('lib_max') or 0.0)
    except Exception as e:
        print('ERROR', mid, repr(e)); n_err += 1
    BASE[mid] = (smis, keys, lib_max, scs, forms)
print('errors', n_err, '| empty base lists', sum(not v[0] for v in BASE.values()), '| POOLPOP off',
      f'{time.time()-T0:.0f}s', flush=True)
'''Keep ranked overflow for append-only final coverage.'''
BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}
"""
# яч. 22 (ICEBERG/GLACIER): без del V, E, bank (NameError глушил ICE и GLACIER). Вход ICE не меняется: BASE ∪ ENG ∪ PC
# у молекул со списком Engine 2; без него скоры ICE/GL нигде не используются (BASE_ICE выключен, яч. 26/30 и
# _factorial_entry такие молекулы пропускают) — их, как в E006, не считаем (на скрытом тесте ENG покрывает всё)
NO_E1_DEL_OLD = "    del V, E, bank; gc.collect(); torch.cuda.empty_cache()\n"
NO_E1_DEL_NEW = "    gc.collect(); torch.cuda.empty_cache()   # NO-E1 (kratosyan): моделей Engine 1 в памяти нет\n"
# яч. 24 (гейт PubChem → run_manifest): без MANIFEST v4b
NO_E1_MAN_OLD = "               families=MAN['families'],\n"
NO_E1_MAN_NEW = "               base_src=BASE_SRC,   # NO-E1 (kratosyan): без MANIFEST v4b (было семейства Engine 1)\n"
PSEUDO_DUMP_NOE1_OLD = "             pc_meta={"
PSEUDO_DUMP_NOE1_NEW = ("             ours_extra=globals().get('OURS_EXTRA', {}), base_src=globals().get('BASE_SRC'),\n"
                        + PSEUDO_DUMP_NOE1_OLD)

# ---- --e1-own (WP7): Engine 1 как E1-lite на наших весах вместо v4n ahmedberatozer ---------------------------------
# Код движка — наш MIT-порт (kratosyan/casmi-e1fpnet-code, casmi/e1: engine, speclib = library.py, pool, frag, derive,
# ranker, search, fpnet, chem, spectra, build); банк FPNet — наш S0 (S0/fpnet_S0.pt выхода casmi-e1fpnet-hs0: наш цикл
# casmi.e1.train, только train.parquet); ранкер — наш E1-lite (ranker_e1lite.pkl выхода casmi-e1rank: LightGBM на 94
# признаках Engine.run, обучен на нашей симуляции casmi.e1.sim; формат ranker_v4b.pkl). Без V1FE и семейств fe_v4, без
# fe_A / fe_B / fe_D, без fragnet и приоров derivation. Минимальная правка яч. 7/17/18/20/22/24 (нумерация c10) — по
# шапке src/casmi/e1/rank.py; в E006 это ячейки настройки, кода движка, движка, BASE, ICE и слияния PubChem. POOLPOP
# (популярность строк пула, dmitriigluzdov pool_lsid / pool_lpmid — данные, E1-13) остаётся как в E006 (μ 0.15
# подобран под v4n, не перекалиброван).
E1_OWN_KERNELS = ("casmi-e1fpnet-hs0", "casmi-e1rank")      # по умолчанию: (банк FPNet S0, ранкер E1-lite)
E1_OWN_FILES = (PC_E1_MODELS[0], "ranker_e1lite.pkl")       # файл выхода кернела слота: S0/fpnet_S0.pt, ранкер
E1_OWN_MODULES = ("engine.py", "speclib.py", "pool.py", "frag.py", "derive.py", "ranker.py", "search.py", "fpnet.py",
                  "chem.py", "spectra.py", "build.py")        # модули порта под casmi.e1 (ссылки)
E1_OWN_LICENSE = "LICENSE-MIT-ahmedberatozer.txt"
E1_OWN_WEIGHTS = ("casmi26-fpnet-full1", "casmi26-v4b-models")   # датасеты весов Engine 1 ahmedberatozer — не подключать
E1_OWN_BAD_FILES = ("fpnet_full1.pt", "ranker_v4b.pkl", "fe_A.pt", "fe_B.pt", "fe_D.pt")   # их веса Engine 1 — нигде
# имена, которые find() E006 / Engine 2 ищут по всем датасетам (самый короткий путь): во входах E1-OWN их быть не должно
# (ячейке — BIO_FIND_NAMES ∪ эти, см. patch_e1_own)
E1_OWN_FIND_EXTRA = ("pseudo_test.parquet", "pseudo_sample_submission.csv", "train_structs.parquet", "train_fp_sel.npy",
                     "pool_frag_off.npy", "pool_frag_mass.npy", "ice_runner.py", "gl_runner.py")
E1_OWN_DROP = ["ahmedberatozer/casmi26-fpnet-full1",          # E1-1: банк FPNet v4n (без --clean тоже не нужен)
               "ahmedberatozer/casmi26-v4b-models"]           # E1-2…E1-6, E1-10: веса и код v4n (код — наш порт)
E1_OWN_MARK = "# E1-OWN (kratosyan): Engine 1 = E1-lite"
# AST-проверка сборки с --e1-own (check_e1_own): этих имён в коде ячеек нет — ни обёртки V1FE, ни MANIFEST v4b
E1_OWN_NAMES_GONE = ("V", "MAN", "v1engine", "V4CODE", "V4MOD", "_FULL")
E1_OWN_DOC = """'''## 5. Engine 1: the v1 engine as E1-lite, on our weights

This step builds the spectral library from `train.parquet` and links the precomputed candidate pool: training structures
plus COCONUT, about 711k in total (ahmedberatozer's `casmi26-v2-pool`, data). The engine is Ahmed Berat Özer's v1 engine
code (MIT), taken from our port `casmi-e1fpnet-code`. Its FPNet bank is our model S0 (`casmi-e1fpnet-hs0`, our training
loop on `train.parquet`) and its ranker is our LightGBM E1-lite (`casmi-e1rank`, trained on our simulation of this
engine). There are no feature families (fe_v4), no FPNet A/B/D and no fragnet or derivation priors.
'''
"""
E1_OWN_BASE_DOC = [("For each molecule, v4n scores candidates with FPNet fingerprints, its feature families and a 4-booster "
                    "LightGBM ranker, and keeps the top 60.",
                    "For each molecule, E1-lite scores candidates with the engine's 94 features (library, analogs, our "
                    "FPNet S0, fragmentation, subformula, generated candidates) and our 4-booster LightGBM ranker, and "
                    "keeps the top 60."),
                   ("This step added +0.010 on the leaderboard.",
                    "This step added +0.010 on the leaderboard with v4n; its weight 0.15 is kept for E1-lite.")]
E1_OWN_CELL = r"""# E1-OWN (kratosyan): Engine 1 = E1-lite на наших весах (WP7, docs/compliance-2026-10-15.md) вместо v4n ahmedberatozer
# (банк fpnet_full1, FPNet A/B/D, семейства fe_v4, ranker v4b: кода обучения нет — не подключены). Код движка — наш
# MIT-порт его пакета casmi (kratosyan/casmi-e1fpnet-code: casmi/e1 + LICENSE-MIT-ahmedberatozer.txt), банк FPNet —
# наш S0 (наш цикл casmi.e1.train, только train.parquet), ранкер — наш E1-lite (LightGBM на 94 признаках Engine.run,
# обучен на нашей симуляции casmi.e1.sim). Ячейка находит их во входах и строит E1CODE/casmi/e1 из ссылок на модули
# порта (ячейки движка импортируют casmi.e1.*). assert вне try: нет файла, их два, веса Engine 1 ahmedberatozer во
# входах, порт без лицензии или не один, во входах E1 — имена, которые find() ищет по всем датасетам, — ноутбук падает
# (на скрытом прогоне входы те же, что на коммите).
import shutil
E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE = __KERNELS__, __FILES__, __CODE__
E1_OWN_MODULES, E1_OWN_LICENSE = __MODULES__, __LICENSE__
E1_OWN_WEIGHTS, E1_OWN_BAD_FILES, E1_OWN_FIND_NAMES = __WEIGHTS__, __BAD_FILES__, __FIND_NAMES__
# --robust: аддукт объединённого спектра в engine.py порта — max по списку, а не по множеству (при равенстве частот
# порядок множества строк зависит от хеш-сида процесса ядра; движок работает в ядре) — тогда вместо ссылки копия с правкой
E1_OWN_TIE_FIX = __TIE_FIX__
_E1_TIE = re.compile(r'max\(set\(adducts\),(\s*)key=adducts\.count\)')
E1_OWN_DIR = '/kaggle/working/e1own'
def _e1_input(slug):
    '''Каталог датасета / выхода кернела slug в /kaggle/input (обе раскладки путей Kaggle); нет — assert.'''
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=slug)) if os.path.isdir(h)}, key=len)
    assert _h, ('E1-OWN: не подключён', slug)
    return _h[0]
_w = sorted({h for _s in E1_OWN_WEIGHTS for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
             for h in glob.glob(pat.format(s=_s))})
assert not _w, ('E1-OWN: подключены веса Engine 1 ahmedberatozer (без кода обучения)', _w)
_w = sorted(p for _f in E1_OWN_BAD_FILES for p in glob.glob(os.path.join('/kaggle/input', '**', _f), recursive=True))
assert not _w, ('E1-OWN: во входах файлы весов Engine 1 ahmedberatozer', _w)
_e1p = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(_e1_input(E1_OWN_CODE), '**', 'e1', 'engine.py'),
                                                     recursive=True)
               if all(os.path.isfile(os.path.join(os.path.dirname(p), _f)) for _f in E1_OWN_MODULES + (E1_OWN_LICENSE,))})
assert len(_e1p) == 1, ('E1-OWN: MIT-порт casmi/e1 не найден или найден не один', _e1p)
E1_PORT = _e1p[0]
E1_OWN_INFO = dict(code=E1_PORT, code_sha256={_m: sha256(os.path.join(E1_PORT, _m)) for _m in E1_OWN_MODULES})
for _k, _slug, _rel in zip(('s0', 'ranker'), E1_OWN_KERNELS, E1_OWN_FILES):
    _hits = glob.glob(os.path.join(_e1_input(_slug), '**', _rel), recursive=True)
    assert len(_hits) == 1 and os.path.isfile(_hits[0]), ('E1-OWN: файл', _slug, _rel, _hits)
    E1_OWN_INFO[_k] = dict(kernel=_slug, file=_rel, path=_hits[0], sha256=sha256(_hits[0]))
_clash = sorted({(_s, os.path.relpath(p, _e1_input(_s))) for _s in dict.fromkeys((E1_OWN_CODE,) + tuple(E1_OWN_KERNELS))
                 for p in glob.glob(os.path.join(_e1_input(_s), '**', '*'), recursive=True)
                 if os.path.basename(p) in E1_OWN_FIND_NAMES or p.endswith('.whl')})
assert not _clash, ('E1-OWN: во входах E1 имена, которые find() ищет по всем датасетам', _clash)
with open(E1_OWN_INFO['ranker']['path'], 'rb') as _f:
    _rk = pickle.load(_f)
assert (isinstance(_rk, dict) and _rk.get('kind') == 'e1lite' and len(_rk.get('features') or []) == 94
        and _rk.get('boosters') and all(isinstance(_b, str) for _b in _rk['boosters'])), \
    ('E1-OWN: не ранкер E1-lite', type(_rk), _rk.get('kind') if isinstance(_rk, dict) else None)
E1_OWN_INFO['ranker'].update(n_boosters=len(_rk['boosters']), rounds=_rk.get('rounds'), lightgbm=_rk.get('lightgbm'),
                             cv_mrr=((_rk.get('cv') or {}).get('all') or {}).get('mrr'))
del _rk
shutil.rmtree(E1_OWN_DIR, ignore_errors=True)       # заново: в E1CODE только ссылки на модули порта
E1CODE = os.path.join(E1_OWN_DIR, 'code')
os.makedirs(os.path.join(E1CODE, 'casmi', 'e1'))
with open(os.path.join(E1CODE, 'casmi', '__init__.py'), 'w') as _f:
    _f.write('# E1-OWN (kratosyan): пакет-обёртка; движок Engine 1 — casmi.e1 (ссылки на MIT-порт casmi-e1fpnet-code)\n')
with open(os.path.join(E1CODE, 'casmi', 'e1', '__init__.py'), 'w') as _f:
    _f.write('# E1-OWN (kratosyan): модули — ссылки на MIT-порт кода ahmedberatozer (kratosyan/casmi-e1fpnet-code)\n')
E1_OWN_INFO['patched'] = {}
for _m in E1_OWN_MODULES + (E1_OWN_LICENSE,):
    _src, _dst = os.path.join(E1_PORT, _m), os.path.join(E1CODE, 'casmi', 'e1', _m)
    _txt = open(_src, encoding='utf-8').read() if E1_OWN_TIE_FIX and _m.endswith('.py') else ''
    if _E1_TIE.search(_txt):
        with open(_dst, 'w', encoding='utf-8') as _f:
            _f.write(_E1_TIE.sub(r'max(adducts,\1key=adducts.count)', _txt))
        E1_OWN_INFO['patched'][_m] = dict(n=len(_E1_TIE.findall(_txt)), sha256=sha256(_dst))
    else:
        os.symlink(_src, _dst)
# модули движка — только файлы E1CODE (ссылки на порт, копии с правкой --robust, обёртки __init__)
_E1_OK = {os.path.realpath(p) for p in glob.glob(os.path.join(E1CODE, 'casmi', '**', '*.py'), recursive=True)}
def _e1_own_check():
    '''Каждый загруженный модуль casmi / casmi.* — из E1CODE (порт); иначе assert (чужой casmi в sys.path).'''
    _bad = {k: getattr(m, '__file__', None) for k, m in list(sys.modules.items())
            if (k == 'casmi' or k.startswith('casmi.'))
            and os.path.realpath(getattr(m, '__file__', None) or '?') not in _E1_OK}
    assert not _bad, ('E1-OWN: casmi не из MIT-порта', _bad)
    return sorted(k for k in sys.modules if k == 'casmi' or k.startswith('casmi.'))
print('E1-OWN: E1CODE', E1CODE, '->', E1_PORT, '| S0', E1_OWN_INFO['s0']['path'], '| ranker',
      E1_OWN_INFO['ranker']['path'], 'boosters', E1_OWN_INFO['ranker']['n_boosters'], 'CV MRR',
      E1_OWN_INFO['ranker']['cv_mrr'], f'{time.time()-T0:.0f}s', flush=True)
"""
# яч. 17 (код движка): наш порт вместо V4CODE, без fe_v4 в sys.path
E1_OWN_CACHE = [
    ("'''v1 engine code (the 0.358 model's engine) + fe_v4; pool symlinks; spectrum cache from train.parquet'''\n",
     "'''E1-OWN (kratosyan): v1 engine code = our MIT port (casmi.e1 in E1CODE, previous cell; no fe_v4); pool symlinks; "
     "spectrum cache from train.parquet'''\n"),
    ("sys.path.insert(0, V4CODE)\n", "sys.path.insert(0, E1CODE)\n"),
    ("from casmi.build import build_spec_cache\n", "from casmi.e1.build import build_spec_cache\n"),
    ("sys.path.insert(1, os.path.join(V4CODE, 'fe_v4'))\n",
     "print('E1-OWN: modules', _e1_own_check())   # только модули порта, без fe_v4\n"),
]
# яч. 18 (движок): E1-lite — Engine без V1FE, банк — ровно наш S0, ранкер — наш E1-lite (тот же rank_score)
E1_OWN_ENGINE = r"""'''E1-OWN (kratosyan): E1-lite — the v1 engine exactly as in v3.6 (EngineCfg(generate=True)) from our MIT port, FP bank
= our S0 only (no fallback), our ranker E1-lite on the 94 engine features; no V1FE wrapper, no fe_v4 families, no
FPNet A/B/D, no fragnet / derivation priors'''
import numpy as np, pandas as pd, torch, lightgbm as lgb
from casmi.e1.speclib import Library
from casmi.e1.pool import Pool
from casmi.e1.engine import Engine, EngineCfg, FEATURES
from casmi.e1 import fpnet, chem
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
_s0 = E1_OWN_INFO['s0']['path']
assert (os.path.basename(_s0) == 'fpnet_S0.pt' and os.path.realpath(_s0).startswith(
    os.path.realpath(_e1_input(E1_OWN_KERNELS[0])) + os.sep)), ('E1-OWN: банк FPNet не наш S0', _s0)
bank = fpnet.ModelBank([_s0], device=dev)            # ровно наш S0: запасного пути нет
assert len(bank.models) == 1 and bank.nbits == P.nbits, ('E1-OWN: банк S0 не под пул', len(bank.models), bank.nbits,
                                                         P.nbits)
print('engine FP bank: our S0', _s0, flush=True)
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
with open(E1_OWN_INFO['ranker']['path'], 'rb') as _f:
    RK = pickle.load(_f)
assert RK.get('kind') == 'e1lite' and list(RK['features']) == list(FEATURES), \
    ('E1-OWN: признаки ранкера не FEATURES движка', RK.get('kind'), len(RK.get('features') or []))
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f'ranker features not produced (would be zero-filled): {miss}'
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
_rs = rank_score(np.zeros((2, len(FEATURES)), np.float32), list(FEATURES))
assert _rs.shape == (2,) and np.isfinite(_rs).all(), ('E1-OWN: ранкер не считает', _rs)
E1_OWN_INFO.update(device=dev, nbits=int(bank.nbits), lightgbm_runtime=lgb.__version__, modules=_e1_own_check())
print('E1-OWN: ranker', RK.get('kind'), 'lightgbm', RK.get('lightgbm'), '-> runtime', lgb.__version__, flush=True)
print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')
"""
# яч. 20 (BASE): Engine.run вместо V.run, скор — наш ранкер на 94 признаках; POOLPOP и остальное — E006
E1_OWN_BASE = [
    ("'''all molecules -> base lists (v3.6 spectra construction and ordering)'''\n",
     "'''all molecules -> base lists (v3.6 spectra construction and ordering; E1-OWN: Engine.run + our ranker E1-lite)'''\n"),
    ("            C, X, F, names, info = V.run(spectra, target)\n",
     "            C, X, info = E.run(spectra, target)   # E1-OWN (kratosyan): E1-lite — Engine.run, без семейств\n"),
    ("                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))\n",
     "                score = rank_score(X, list(FEATURES))   # E1-OWN: наш ранкер E1-lite на 94 признаках движка\n"),
]
# яч. 22 (ICE): обёртки V нет — del без неё (иначе NameError внутри try ICE: молча теряются ICE и GLACIER)
E1_OWN_DEL_NEW = "    del E, bank; gc.collect(); torch.cuda.empty_cache()   # E1-OWN (kratosyan): E1-lite, обёртки V нет\n"
# яч. 24 (слияние PubChem → run_manifest): без MANIFEST v4b, семейств нет; наши модели — с sha256
E1_OWN_MAN_NEW = ("               families=[],   # E1-OWN (kratosyan): E1-lite без семейств fe_v4 (MANIFEST v4b не "
                  "подключён)\n               e1_own=E1_OWN_INFO,\n")
# яч. 7 (настройка) с --clean: описание; без --clean — только пути и проверка MANIFEST v4b (пути v3 остаются)
C7_DOC_E1_OWN = ("'''Setup of the v4n notebook (ahmedberatozer lineage). CLEAN build (kratosyan): ahmedberatozer's engine-1 "
                 "weights (FPNet bank fpnet_full1, feature families, ranker v4b) and the v3 PubChem FPNet are not loaded; "
                 "engine 1 runs as E1-lite on our weights (cells of section 5). Here: paths, the RDKit wheel and "
                 "constants.'''\n")
E1_OWN_V4_OLD = r"""V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))
"""
E1_OWN_V4_NEW = "# E1-OWN (kratosyan): без ahmedberatozer/casmi26-v4b-models — Engine 1 = E1-lite (наш порт и наши веса)\n"
E1_OWN_C7_MAN_NEW = ("print('E1-OWN: no v4b manifest', '\\nV3CODE', V3CODE, '\\nPOOL', POOL_DIR, '\\nPC', PC_DIR, '\\nCOMP', "
                     "COMP, f'{time.time()-T0:.0f}s')\n")
CREDITS_E1_OWN = ("@ahmedberatozer — engine, ranker, pool, PubChem, full FPNet and simulator packages: "
                  "https://www.kaggle.com/ahmedberatozer (this fork runs his engine-1 code, MIT, as E1-lite on our FPNet "
                  "S0 and our ranker; it does not use his FPNet bank, feature families or ranker__PC_FP__)\n")
ATTRIBUTION_E1_AT = "- ICEBERG and GLACIER models: "
ATTRIBUTION_E1_OWN = """- Engine 1 (this build): E1-lite. ahmedberatozer's v1 engine code (`casmi`: engine, library, pool, frag, derive,
  search, fpnet, chem, spectra, build, ranker; MIT) from our port `casmi-e1fpnet-code`, with our FPNet S0
  (`__S0__`, our training loop, train.parquet only) as its FP bank and our LightGBM ranker E1-lite on the engine's
  94 features (`__RANK__`, trained on our simulation of this engine on train.parquet); no fe_v4 feature families,
  no FPNet A/B/D, no fragnet or derivation priors. Pool popularity re-rank: dmitriigluzdov's `pool_lsid` / `pool_lpmid`.
"""

# ---- --e1-bank (m5): банк FPNet E1-lite из нескольких НАШИХ моделей; --e1-rank-kernel: ранкер E1-lite из другого кернела
# fpnet.ModelBank порта (src/casmi/e1/fpnet.py) грузит модели по списку путей; logits_el усредняет СЫРЫЕ логиты (и головы
# элементов) моделей поэлементно (torch.stack(...).mean(0)), nbits банка — у первой модели: при разных nbits stack упал бы
# только на первой молекуле — ячейка движка проверяет nbits каждой модели против пула заранее (assert вне try). Имя →
# файл выхода кернела: S0 и H — кернел слота S0 (--e1-own, по умолчанию casmi-e1fpnet-hs0; H — без фолда 0 и структур
# наших сплитов), S1 — второй кернел --pc-e1 (по умолчанию casmi-e1fpnet-s1; та же модель, что слот 1 PubChem-канала).
# Банк 'S0' (по умолчанию) — сборка побайтно прежняя. Пары на псевдотесте (окно / формула, §31): S0 0.700 / 0.787,
# S0+S1 0.710 / 0.795, S0+S1+H 0.715 / 0.797 (только f·z, не ранкер; +0.015 окна на 140 молекулах ≈ 2 молекулы, шум;
# S0+H = S0). Ранкер E1-lite обучен на строках симуляции с банком H (одна модель): усреднение логитов меняет шкалу
# признаков fz_* / fp_*. S1 обучена БЕЗ BCE (--w-bce 0, artifacts/kaggle/casmi-e1fpnet-s1/run.py JOBS; BCE держит z
# логитами вероятностей — шапка src/casmi/e1/train.py, а fp_ll / fp_cos / fp_tan берут sigmoid(z)) и намного острее:
# итоговый train CE при tau 25.28 — S1 0.435 (top1 0.89), S0 1.498 (0.745), H 1.213 (0.783), так что в простом среднем
# сырых логитов S1 задаёт шкалу. Поэтому банк — не первым сабмитом и не вместе с другой правкой: m5a = m4 + только
# --e2-depth, m5b = m4 + только --e1-bank (+ m5b-pseudo: BASE MRR / recall@60 против m4-pseudo — ворота банка); m5 (оба)
# — после обоих. Ячейка движка печатает средний |z| каждой модели банка и пометку о моделях без BCE (E1_BANK_NO_BCE).
E1_BANK_FILES = {"S0": PC_E1_MODELS[0], "S1": PC_E1_MODELS[1], "H": "H/holdout_H.pt"}
E1_BANK_NO_BCE = ("S1",)                                         # модели банка, обученные с --w-bce 0
E1_RANK_FILES = {"casmi-e1rank": "ranker_e1lite.pkl",            # известные кернелы ранкера → имя pickle в их выходе
                 "casmi-e1rank-sweep": "ranker_e1lite_v2.pkl"}
E1_BANK_MARK = "# E1-BANK (kratosyan):"
# ячейка E1-OWN (шаблон, до fill): + E1_OWN_BANK, поиск каждой модели банка (ровно один файл, sha256), проверка find-имён
# и в кернелах банка, банк в печати
E1_BANK_CELL = [
    ("E1_OWN_WEIGHTS, E1_OWN_BAD_FILES, E1_OWN_FIND_NAMES = __WEIGHTS__, __BAD_FILES__, __FIND_NAMES__\n",
     "E1_OWN_WEIGHTS, E1_OWN_BAD_FILES, E1_OWN_FIND_NAMES = __WEIGHTS__, __BAD_FILES__, __FIND_NAMES__\n"
     "# E1-BANK (kratosyan): банк FPNet движка — несколько НАШИХ моделей (имя, кернел, файл его выхода), S0 первой; ячейка\n"
     "# движка грузит их одним ModelBank (логиты усредняются), чужих весов в банке нет (assert ниже и в ячейке движка)\n"
     "E1_OWN_BANK = __BANK__\n"),
    ("    E1_OWN_INFO[_k] = dict(kernel=_slug, file=_rel, path=_hits[0], sha256=sha256(_hits[0]))\n",
     "    E1_OWN_INFO[_k] = dict(kernel=_slug, file=_rel, path=_hits[0], sha256=sha256(_hits[0]))\n"
     "E1_OWN_INFO['bank'] = {}\n"
     "for _n, _slug, _rel in E1_OWN_BANK:                 # E1-BANK: каждая модель — ровно один файл выхода нашего кернела\n"
     "    _hits = glob.glob(os.path.join(_e1_input(_slug), '**', _rel), recursive=True)\n"
     "    assert len(_hits) == 1 and os.path.isfile(_hits[0]), ('E1-OWN: модель банка', _n, _slug, _rel, _hits)\n"
     "    E1_OWN_INFO['bank'][_n] = dict(kernel=_slug, file=_rel, path=_hits[0], sha256=sha256(_hits[0]))\n"
     "assert (list(E1_OWN_INFO['bank']) == [_b[0] for _b in E1_OWN_BANK] and E1_OWN_BANK[0][0] == 'S0'\n"
     "        and E1_OWN_INFO['bank']['S0']['path'] == E1_OWN_INFO['s0']['path']\n"
     "        and len({_m['sha256'] for _m in E1_OWN_INFO['bank'].values()}) == len(E1_OWN_BANK)), \\\n"
     "    ('E1-OWN: банк — S0 первой, без повторов имён и файлов', E1_OWN_INFO['bank'])\n"),
    ("for _s in dict.fromkeys((E1_OWN_CODE,) + tuple(E1_OWN_KERNELS))\n",
     "for _s in dict.fromkeys(\n"
     "                     (E1_OWN_CODE,) + tuple(E1_OWN_KERNELS) + tuple(_b[1] for _b in E1_OWN_BANK))   # E1-BANK\n"),
    ("'| S0', E1_OWN_INFO['s0']['path'], '| ranker',\n",
     "'| S0', E1_OWN_INFO['s0']['path'], '| bank',\n      ' + '.join(E1_OWN_INFO['bank']), '| ranker',\n"),
]
E1_BANK_ENGINE_OLD = """bank = fpnet.ModelBank([_s0], device=dev)            # ровно наш S0: запасного пути нет
assert len(bank.models) == 1 and bank.nbits == P.nbits, ('E1-OWN: банк S0 не под пул', len(bank.models), bank.nbits,
                                                         P.nbits)
print('engine FP bank: our S0', _s0, flush=True)
"""
E1_BANK_ASSIGN = "_bank = [E1_OWN_INFO['bank'][_n]['path'] for _n, _k, _f in E1_OWN_BANK]"
E1_BANK_CALL = "fpnet.ModelBank(_bank, device=dev)"
E1_BANK_ENGINE_NEW = E1_BANK_MARK + """ банк — наши модели E1_OWN_BANK (ячейка E1-OWN: ровно один файл каждой, sha256),
# S0 первой; ModelBank усредняет сырые логиты моделей (logits_el), nbits — у первой, поэтому у каждой — как у пула
""" + E1_BANK_ASSIGN + """
assert _bank[0] == _s0 and all(_p.endswith(os.sep + _f) and os.path.realpath(_p).startswith(
    os.path.realpath(_e1_input(_k)) + os.sep) for _p, (_n, _k, _f) in zip(_bank, E1_OWN_BANK)), \\
    ('E1-OWN: банк FPNet не из наших кернелов', _bank)
_tb = time.time()
bank = """ + E1_BANK_CALL + """   # ровно наш банк: запасного пути нет
_tb = time.time() - _tb
assert len(bank.models) == len(_bank) and all(int(_m.nbits) == P.nbits for _m in bank.models), \\
    ('E1-OWN: банк не под пул', [int(_m.nbits) for _m in bank.models], P.nbits)
# цена банка: каждый вызов logits_el — прямой проход каждой модели (на молекулу два вызова: её спектры и объединённые по
# полярности), то есть FPNet-часть Engine.run ×N к одному S0; замер — синтетическая молекула (3 спектра + 1 объединённый)
_pm, _pi = fpnet.prep_peaks(np.linspace(60.0, 400.0, 230), np.linspace(1.0, 0.01, 230), 401.0)
_its = [dict(mz=_pm, it=_pi, prec=401.0, adduct_ix=0, ce=40.0, ce_known=1.0, n_merged=1, mode=1.0)] * 3
bank.logits_el(_its)                                 # прогрев
_tc = time.time(); bank.logits_el(_its); bank.logits_el(_its[:1]); _tc = time.time() - _tc
E1_OWN_INFO['bank_timing'] = dict(n_models=len(bank.models), load_s=round(_tb, 3), molecule_s=round(_tc, 5))
print('engine FP bank: our', ' + '.join(E1_OWN_INFO['bank']), _bank, flush=True)
print(f'E1-OWN: FPNet bank of {len(bank.models)} models on {dev} (inference x{len(bank.models)} of S0 alone): '
      f'load {_tb:.1f}s, {_tc * 1000:.1f} ms per molecule, ~{_tc * 400:.0f}s per 400 molecules', flush=True)
# шкала логитов: средний |z| каждой модели банка (копия банка из одной модели) и их среднего на той же синтетической
# молекуле — простое среднее сырых логитов задаёт модель с крупными |z|; ранкер E1-lite обучен на строках банка из
# одной H
import copy as _copy
_za = {}
for _bnm, _bm in zip(E1_OWN_INFO['bank'], bank.models):
    _bv = _copy.copy(bank); _bv.models = [_bm]
    _za[_bnm] = round(float(np.abs(_bv.logits(_its)).mean()), 4)
del _bv, _bm                                           # ни одна ссылка на модели, кроме bank (ICE: del E, bank)
_za['mean'] = round(float(np.abs(bank.logits(_its)).mean()), 4)
E1_OWN_INFO['bank_timing']['mean_abs_logit'] = _za
print('E1-OWN: mean |logit| per bank model and of their average (synthetic molecule):', _za, flush=True)
_bnb = [_bnm for _bnm in E1_OWN_INFO['bank'] if _bnm in """ + repr(E1_BANK_NO_BCE) + """]
if _bnb:
    print('E1-OWN: note: bank models trained without BCE (--w-bce 0):', _bnb, '- their raw logits are not anchored as '
          'probability logits and may dominate the plain mean (mean |logit| above); the E1-lite ranker was trained on '
          'simulation rows of bank H alone', flush=True)
"""
E1_BANK_DOC_OLD = "Its FPNet bank is our model S0 (`casmi-e1fpnet-hs0`, our training\nloop on `train.parquet`)"
E1_BANK_ATTR_OLD = "with our FPNet S0\n  (`__S0__`, our training loop, train.parquet only) as its FP bank"
E1_BANK_CREDITS_OLD = "on our FPNet S0 and our ranker"

# ---- --e2-depth N (m5): max_depth HGB-ранкеров Engine 2 (dmitriigluzdov/casmi-26-from-spectra-to-structures v51: 6 → 7,
# LB 0.446 → 0.450 по его замеру; docs/public-notebooks-2026-10-17.md п. 1). Литералы ENG_FILES: casmi_engine.py RANK.GBM
# (nofp-ранкер fit_rankers) и pv.py CFG.GBM (pv-ранкер fit_pv_rankers; с --e2-nofp не вызывается). eng_runner GBM не
# переопределяет (только W_A / SEEDS / N_ANALOG) — проверка в нём (assert до E.main: сбой → ENG пуст → assert покрытия
# Engine 2 роняет ноутбук) и печать в конце (её видно в хвосте stdout, который печатает ячейка). Без флага — побайтно E006.
E2_DEPTH_GBM = ("    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, "
                "l2_regularization=1.0)\n")
E2_DEPTH_FILES = (("casmi_engine.py", "class RANK:"), ("pv.py", "class CFG:"))   # (файл, якорь его литерала)
E2_DEPTH_RUNNER_ANCHOR = "E.RANK.W_A = (0.35, 0.55)"
E2_DEPTH_RUNNER_OLD = "    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200\n"
E2_DEPTH_RUNNER_CHECK = ("    assert E.RANK.GBM['max_depth'] == {n} and E.CFG.GBM['max_depth'] == {n}, "
                         "('E2-DEPTH', E.RANK.GBM, E.CFG.GBM)   # E2-DEPTH (kratosyan)\n")
E2_DEPTH_DONE_OLD = "    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)\n"
E2_DEPTH_DONE_PRINT = ("    print('E2-DEPTH (kratosyan): HGB max_depth', E.RANK.GBM['max_depth'], '(RANK.GBM, nofp ranker) /',\n"
                       "          E.CFG.GBM['max_depth'], '(CFG.GBM, pv ranker); E006: 6', flush=True)\n")
# источник глубины — и в блоке Attribution первой ячейки (после пункта Engine 2), если он есть в сборке
E2_DEPTH_ATTR_AT = "- ahmedberatozer: candidate pool"
E2_DEPTH_ATTR = ("- Engine 2 rankers (this build): HistGradientBoosting max_depth {n} instead of 6 "
                 "(RANK.GBM / CFG.GBM), the change of\n  dmitriigluzdov's public notebook "
                 "`casmi-26-from-spectra-to-structures` v51 (6 -> 7; by the author's note first\n  used by "
                 "ghazarosbarseghyan91 / evgendvorkin v14, not verified by us).\n")

# яч. 29 (финальный проход): хвост DreaMS (hengck23) — глобальный поиск dreams_np_*.npy по всем датасетам
DREAMS_GLOB_OLD = "_dm_paths = sorted(glob.glob('/kaggle/input/**/dreams_np_mass.npy', recursive=True))\n"
DREAMS_GLOB_NEW = ("_dm_paths = []   # NO-DREAMS (kratosyan): хвост DreaMS (hengck23-dreams-enveda-casmi26) удалён — "
                   "нет кода обучения\n")
DREAMS_BLOCK_OLD = """    if len(_revised) < 25 and np.isfinite(_target) and _target > 0 and _dm_paths:
        if _dm_mass is None:
            _dd = Path(_dm_paths[0]).parent
            _dm_mass = np.load(_dd / 'dreams_np_mass.npy').astype(np.float64)
            _dm_smiles = np.load(_dd / 'dreams_np_smiles.npy', allow_pickle=True)
            assert len(_dm_mass) == len(_dm_smiles)
            _dm_order = np.argsort(_dm_mass, kind='stable')
            _dm_sorted = _dm_mass[_dm_order]
        _lo, _hi = np.searchsorted(_dm_sorted, [_target * (1 - 10e-6), _target * (1 + 10e-6)])
        _ix = _dm_order[_lo:_hi]
        _ix = _ix[np.argsort(np.abs(_dm_mass[_ix] - _target), kind='stable')]
        _mass_candidates = [s.decode() if isinstance(s, bytes) else str(s) for s in _dm_smiles[_ix]]
        _revised = safe_extend(_revised, _mass_candidates)
        _dreams_used += len(_revised) - _after_ranked
"""

# E2-NOFP (WP3, патчи a, b): встроенные исходники Engine 2 (литералы ячейки ENG_FILES) правятся при сборке
E2NOFP_RUNNER = [
    ("    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) "
     "if 'casmi26-fp-models-v2' in p)\n",
     "    fp_models = []   # E2-NOFP (kratosyan): без FPNet prvsiyan (casmi26-fp-models-v2) — FP-признаки нулевые\n"),
    ("E.find('rank_train.npz'), fp_models,", "None, fp_models,"),
    ("    bl = E.blend_scores(S['pv'], S['ours'], 0.88)\n",
     "    bl = S['ours']   # E2-NOFP (kratosyan): только nofp-ранкер (pv-ранкер на rank_train.npz prvsiyan выключен)\n"),
]
E2NOFP_ENGINE = [
    ('''    pvr, nfeat = fit_pv_rankers(pv_rank_path)
    s_pv = score_molecules(recs, pvr, ["base"], use_fp=True)
    del pvr
    subs = make_submissions(mols, recs, {"blend": blend_scores(s_pv, s_ours, w_pv), "pv": s_pv, "ours": s_ours},
                            sample_path, workers)
''', '''    # E2-NOFP (kratosyan): без pv-ранкера prvsiyan (rank_train.npz) и без FP-моделей — только nofp-ранкер
    assert pv_rank_path is None and not fp_model_paths, (pv_rank_path, fp_model_paths)
    s_pv = None
    subs = make_submissions(mols, recs, {"ours": s_ours}, sample_path, workers)
'''),
]

# ---- --e2-own-fp (WP8): Engine 2 на НАШИХ FPNet и НАШИХ строках ранкеров (план — шапка src/casmi/e2rows.py, шаги 1–6) ----
# FPNet: архитектура и опубликованный скрипт обучения prvsiyan (Apache-2.0) на нашей подготовке данных — полные модели
# single + merged из выхода кернела обучения (casmi-pvfp-train: fp_*_ours.pt; полное расписание casmi-pvfp-long, в т. ч.
# у сокомандника '<owner>/casmi-pvfp-long': fp_*_long.pt; holdout-модели fp_*_h<K>.pt в рантайм не идут). Строки: наша
# симуляция запросов поверх движка E006 (casmi-e2rows-lib, вариант B §32; FP-колонки от holdout-FPNet — OOF):
# pv-ранкер — rank_train_ours.npz, nofp-ранкер — sim_rank_rows_nofp_ours.npz, PairTail — e2_pair_rows_ours.npz.
# Ячейка E2-OWN-FP перед Engine 2 находит каждый файл (ровно один в выходе своего кернела; громкие assert вне try),
# сверяет формат строк по заголовкам npz и пишет пути в JSON (переменная окружения CASMI_E2_OWN_FP): раннер берёт их
# оттуда, а не find() (самый короткий путь по всем датасетам, без проверки единственности). Движок: каждый fit_* —
# через _ours_rows(путь, имя) (assert на имя файла), после load_fp_models — ровно single + merged с битами пула.
# Датасеты prvsiyan casmi26-fp-models-v2 / casmi26-ranker-features и megayak casmi26-simulated-ranker-rows отключены
# (megayak больше ни для чего не нужен — R9), их подключение — assert ячейки и ошибка check_clean.
E2OWN_KERNELS = ("casmi-pvfp-train", "casmi-e2rows-lib")    # по умолчанию: (FPNet single + merged, строки ранкеров)
E2OWN_LONG_SLUG = "casmi-pvfp-long"                         # кернел полного расписания (задание C, docs/team-gpu.md)
# владельцы кернелов --e2-own-fp ('<owner>/<слаг>'): только команда — --user и сокомандники, гоняющие наши скрипты
# (docs/team-gpu.md, docs/msnet-team.md); чужой владелец — ошибка parse_args и check_clean (не опечатка оператора)
E2OWN_TEAM = ("kratosyan", "kartu72", "boyjayy")
E2OWN_MODELS = {"ours": ("fp_single_ours.pt", "fp_merged_ours.pt"),       # casmi-pvfp-train (prepare_kaggle_pvfp.py)
                "long": ("fp_single_long.pt", "fp_merged_long.pt")}       # casmi-pvfp-long (--long)
# семейство FPNet, которым посчитаны FP-колонки известных кернелов строк (holdout-модели fp_*_<семейство>_h<K>.pt):
# casmi-e2rows(-lib) — kartu72/casmi-pvfp-hold0 (110 мин, рецепт casmi-pvfp-train). Рантайм обязан быть того же
# семейства (иначе масштаб логитов FP-колонок у ранкеров на обучении и на инференсе разный): parse_args — по этой
# таблице, ячейка E2-OWN-FP — по e2rows_inputs.json кернела строк (имена holdout-моделей каждого шарда)
E2OWN_ROWS_FAMILY = {"casmi-e2rows-lib": "ours", "casmi-e2rows": "ours"}
E2OWN_HOLD_RE = r"fp_(single|merged)_(ours|long)_h\d+\.pt"
# allowlist выходов кернелов (fnmatch по пути относительно выхода; видимость — как у glob/find(): скрытые не видны
# никому): служебные файлы Kaggle (__notebook__.ipynb, __output__.json, __results__.html, __results___files/, custom.css)
E2OWN_KAGGLE_META = ("__*", "custom.css")
E2OWN_ROWS_EXTRA = ("e2rows_inputs.json", "e2rows_summary.json", "e2rows_groups.parquet")
# (ключ JSON, файл выхода кернела строк, ширина X, массивы npz, блоки) — форматы casmi.e2rows.merge
E2OWN_ROWS = (("rank_train", "rank_train_ours.npz", 31, ("G", "M", "X", "Y"), None),
              ("nofp", "sim_rank_rows_nofp_ours.npz", 51, ("G", "Q", "S", "X", "Y", "blocks"),
               ("base", "libx", "anapol", "fragx")),
              ("pair", "e2_pair_rows_ours.npz", 39, ("G", "Q", "S", "X", "Y", "blocks"), ("base", "libx")))
E2OWN_MEGAYAK = "megayak/casmi26-simulated-ranker-rows"    # E2-3 / E2-4: nofp и fppair megayak (+ его FPNet, R9)
E2OWN_DROP = E2NOFP_DROP + [E2OWN_MEGAYAK]
E2OWN_DROPPED_DIRS = tuple(d.split("/")[1] for d in E2OWN_DROP)   # ячейка: каталоги этих датасетов во входах — assert
E2OWN_BAD_FILES = ("rank_train.npz", "sim_rank_rows_nofp.npz", "fp_single_s2.pt", "fp_merged_m1.pt")   # их файлы — нигде
# сверх CLEAN_FORBIDDEN при --e2-own-fp: загрузка nofp-строк megayak (в сборках --e2-nofp законна)
E2OWN_FORBIDDEN = ["E.find('sim_rank_rows_nofp.npz')"]
E2OWN_REF_RE = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_-]*/)?[A-Za-z0-9][A-Za-z0-9_-]*")
E2OWN_JSON_ENV = "CASMI_E2_OWN_FP"
E2OWN_MARK = "# E2-OWN-FP (kratosyan): Engine 2 на наших FPNet"
E2OWN_CELL = r"""# E2-OWN-FP (kratosyan): Engine 2 на наших FPNet и наших строках ранкеров (WP8, docs/compliance-2026-10-15.md; план
# подключения — шапка src/casmi/e2rows.py) вместо FPNet prvsiyan (E2-1: подготовка данных не опубликована), строк его
# pv-ранкера (E2-2) и строк megayak (E2-3, E2-4) — их датасеты не подключены (assert ниже):
#   FPNet single + merged — архитектура и опубликованный скрипт обучения prvsiyan (Apache-2.0) на нашей подготовке данных,
#     выход нашего кернела обучения E2_OWN_FP_KERNELS[0]; merged — по «merged» в имени файла, как load_fp_models движка;
#   строки — наша симуляция запросов поверх движка E006 (src/casmi/e2rows.py; FP-колонки — от holdout-FPNet, без утечки),
#     выход E2_OWN_FP_KERNELS[1]; pv-ранкер, nofp-ранкер и PairTail обучаются на них в процессе Engine 2.
# Каждый файл — ровно один в выходе своего кернела (громкие assert вне try: на скрытом прогоне входы те же, что на
# коммите), формат строк сверяется по заголовкам npz; в выходах — только ожидаемые файлы (allowlist); FP-колонки строк
# посчитаны holdout-FPNet того же семейства, что и рантайм (e2rows_inputs.json). Пути — в E2_OWN_FP_JSON (переменная
# окружения CASMI_E2_OWN_FP): раннер Engine 2 берёт их оттуда, а не через find(); в run_manifest.json — E2_OWN_FP_INFO
# (sha256, формы, сводки).
import fnmatch
import re
import zipfile
import numpy as np
E2_OWN_FP_KERNELS, E2_OWN_FP_MODELS, E2_OWN_FP_ROWS = __KERNELS__, __MODELS__, __ROWS__
E2_OWN_FP_DROPPED, E2_OWN_FP_BAD_FILES, E2_OWN_FP_FIND_NAMES = __DROPPED__, __BAD_FILES__, __FIND_NAMES__
E2_OWN_FP_FAMILY, E2_OWN_FP_ALLOWED, E2_OWN_FP_HOLD_RE = __FAMILY__, __ALLOWED__, __HOLD_RE__
E2_OWN_FP_JSON = '/kaggle/working/e2_own_fp.json'
def _e2own_input(ref):
    '''Каталог выхода кернела ref ('<owner>/<slug>') в /kaggle/input (обе раскладки путей Kaggle): с владельцем в пути
    (.../<owner>/<slug>) — ровно один такой; без него (старая раскладка /kaggle/input/<slug>) — только если каталог со
    слагом вообще один (иначе не ясно, чей). Нет или неоднозначно — assert.'''
    _o, _s = ref.split('/')
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=_s)) if os.path.isdir(h)}, key=len)
    assert _h, ('E2-OWN-FP: не подключён', ref)
    _own = [h for h in _h if h.rstrip('/').endswith('/' + _o + '/' + _s)]
    assert len(_own) == 1 or (not _own and len(_h) == 1), ('E2-OWN-FP: выход кернела неоднозначен', ref, _h)
    return (_own or _h)[0]
def _e2own_one(d, name):
    '''Ровно один файл name в каталоге d (на любой глубине); иначе assert.'''
    _hits = glob.glob(os.path.join(d, '**', name), recursive=True)
    assert len(_hits) == 1 and os.path.isfile(_hits[0]), ('E2-OWN-FP: файл', name, d, _hits)
    return _hits[0]
def _e2own_npz(path):
    '''{массив: форма} файла npz — по заголовкам .npy, данные не читаются.'''
    _out = {}
    with zipfile.ZipFile(path) as _zf:
        for _n in _zf.namelist():
            with _zf.open(_n) as _f:
                _v = np.lib.format.read_magic(_f)
                _hd = (np.lib.format.read_array_header_1_0(_f) if _v == (1, 0)
                       else np.lib.format.read_array_header_2_0(_f))
            _out[_n[:-len('.npy')] if _n.endswith('.npy') else _n] = tuple(int(_x) for _x in _hd[0])
    return _out
_w = sorted({h for _s in E2_OWN_FP_DROPPED for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
             for h in glob.glob(pat.format(s=_s))})
assert not _w, ('E2-OWN-FP: подключены FPNet / строки ранкеров prvsiyan или megayak', _w)
_w = sorted(p for _f in E2_OWN_FP_BAD_FILES for p in glob.glob(os.path.join('/kaggle/input', '**', _f), recursive=True))
assert not _w, ('E2-OWN-FP: во входах файлы FPNet / строк ранкеров prvsiyan или megayak', _w)
_fpd, _rwd = _e2own_input(E2_OWN_FP_KERNELS[0]), _e2own_input(E2_OWN_FP_KERNELS[1])
_clash = sorted({(_r, os.path.relpath(p, _d)) for _r, _d in zip(E2_OWN_FP_KERNELS, (_fpd, _rwd))
                 for p in glob.glob(os.path.join(_d, '**', '*'), recursive=True)
                 if os.path.basename(p) in E2_OWN_FP_FIND_NAMES or p.endswith('.whl')})
assert not _clash, ('E2-OWN-FP: во входах Engine 2 имена, которые find() ищет по всем датасетам', _clash)
_odd = sorted({(_r, _rel) for _r, _d, _pats in zip(E2_OWN_FP_KERNELS, (_fpd, _rwd), E2_OWN_FP_ALLOWED)
               for p in glob.glob(os.path.join(_d, '**', '*'), recursive=True) if os.path.isfile(p)
               for _rel in [os.path.relpath(p, _d).replace(os.sep, '/')]
               if not any(fnmatch.fnmatchcase(_rel, _pat) for _pat in _pats)})
assert not _odd, ('E2-OWN-FP: в выходах кернелов FPNet / строк файлы вне allowlist', _odd)
E2_OWN_FP_INFO = dict(kernels=list(E2_OWN_FP_KERNELS), family=E2_OWN_FP_FAMILY, models={}, rows={})
_own = dict(fp_models=[])
for _k, _name in zip(('single', 'merged'), E2_OWN_FP_MODELS):
    _p = _e2own_one(_fpd, _name)
    assert ('merged' in os.path.basename(_p)) == (_k == 'merged'), ('E2-OWN-FP: single / merged по имени файла', _k, _p)
    _own['fp_models'].append(_p)
    E2_OWN_FP_INFO['models'][_k] = dict(kernel=E2_OWN_FP_KERNELS[0], file=_name, path=_p, sha256=sha256(_p),
                                        mb=round(os.path.getsize(_p) / 1e6, 1))
for _k, _name, _width, _keys, _blocks in E2_OWN_FP_ROWS:
    _p = _e2own_one(_rwd, _name)
    _sh = _e2own_npz(_p)
    _n = _sh['X'][0] if len(_sh.get('X', ())) == 2 else 0
    assert (sorted(_sh) == sorted(_keys) and _n > 0 and _sh['X'][1] == _width
            and all(_sh[_a] == (_n,) for _a in _keys if _a not in ('X', 'blocks'))), ('E2-OWN-FP: формат строк', _name, _sh)
    if _blocks is not None:
        with np.load(_p) as _z:
            _b = [str(_x) for _x in _z['blocks']]
        assert _b == list(_blocks), ('E2-OWN-FP: блоки строк', _name, _b)
    _own[_k] = _p
    E2_OWN_FP_INFO['rows'][_k] = dict(kernel=E2_OWN_FP_KERNELS[1], file=_name, path=_p, sha256=sha256(_p),
                                      shape=list(_sh['X']))
# FP-колонки строк — от holdout-FPNet того же семейства, что FPNet рантайма (fp_*_ours_h<K> ↔ fp_*_ours, fp_*_long_h<K>
# ↔ fp_*_long): у каждого шарда в e2rows_inputs.json — пара single + merged, семейство одно и равно рантайму
_shards = json.load(open(_e2own_one(_rwd, 'e2rows_inputs.json')))
_hold = {_s: sorted(str(_m.get('name')) for _m in ((_v.get('models') or {}).get('models') or []))
         for _s, _v in sorted(_shards.items())}
_bad = {_s: _ms for _s, _ms in _hold.items()
        if not (_shards[_s].get('fp') is True and len(_ms) == 2 and all(re.fullmatch(E2_OWN_FP_HOLD_RE, _m) for _m in _ms)
                and [re.fullmatch(E2_OWN_FP_HOLD_RE, _m).group(1) for _m in _ms] == ['merged', 'single'])}
assert _hold and not _bad, ('E2-OWN-FP: у шардов строк нет пары holdout-FPNet single + merged', _bad or _hold)
_fams = sorted({re.fullmatch(E2_OWN_FP_HOLD_RE, _m).group(2) for _ms in _hold.values() for _m in _ms})
assert _fams == [E2_OWN_FP_FAMILY], ('E2-OWN-FP: FP-колонки строк посчитаны FPNet другого семейства, чем у рантайма',
                                     _fams, E2_OWN_FP_FAMILY, _hold)
E2_OWN_FP_INFO['rows_fp_models'] = _hold
for _k, _d, _f in (('fp_summary', _fpd, 'pvfp_summary.json'), ('rows_summary', _rwd, 'e2rows_summary.json')):
    _h = glob.glob(os.path.join(_d, '**', _f), recursive=True)   # справка для run_manifest (не проверка)
    try:
        E2_OWN_FP_INFO[_k] = json.load(open(_h[0])) if len(_h) == 1 else None
    except Exception as _e:
        E2_OWN_FP_INFO[_k] = dict(error=repr(_e))
with open(E2_OWN_FP_JSON, 'w') as _f:
    json.dump(_own, _f)
os.environ['CASMI_E2_OWN_FP'] = E2_OWN_FP_JSON
print('E2-OWN-FP: FPNet', [os.path.basename(p) for p in _own['fp_models']], 'from', _fpd, '| rows',
      {_k: _v['shape'] for _k, _v in E2_OWN_FP_INFO['rows'].items()}, 'from', _rwd, f'{time.time()-T0:.0f}s', flush=True)
"""
# eng_runner.py (литерал ENG_FILES-ячейки): FPNet и строки — из JSON ячейки E2-OWN-FP
E2OWN_RUNNER_FP_OLD = E2NOFP_RUNNER[0][0]
E2OWN_RUNNER_FP_NEW = """    # E2-OWN-FP (kratosyan): наши FPNet (single + merged) и строки ранкеров — пути из ячейки E2-OWN-FP ноутбука (ровно
    # один файл каждого, громкие assert там); FPNet prvsiyan, его строки pv-ранкера и строки megayak не подключены
    E2_OWN = json.load(open(os.environ['CASMI_E2_OWN_FP']))
    fp_models = list(E2_OWN['fp_models'])
    assert [os.path.basename(p) for p in fp_models] == __NAMES__ and all(map(os.path.isfile, fp_models)), \\
        fp_models
"""
E2OWN_RUNNER_MAIN = ("E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz'), fp_models,",
                     "E2_OWN['nofp'], E2_OWN['rank_train'], fp_models,")
# casmi_engine.py: каждый fit_* — только на нашем файле строк; FPNet — ровно single + merged под биты пула
E2OWN_ROWS_FN = '''def _ours_rows(path, name):
    """E2-OWN-FP (kratosyan): строки ранкера — только наш файл name (выход кернела строк, путь из ячейки E2-OWN-FP)."""
    assert path and os.path.basename(str(path)) == name and os.path.isfile(path), ("E2-OWN-FP: строки не наши", path, name)
    return path


'''
E2OWN_ENGINE = [
    ("def fit_rankers(rank_train_path):\n", E2OWN_ROWS_FN + "def fit_rankers(rank_train_path):\n"),
    ("    single, merged, _ = pv_fp.load_fp_models(fp_model_paths, dev)\n",
     "    single, merged, _nb = pv_fp.load_fp_models(fp_model_paths, dev)\n"
     "    # E2-OWN-FP (kratosyan): ровно наши single + merged (merged — по имени файла), биты — как у пула (pool_fps)\n"
     "    assert len(single) == 1 and len(merged) == 1 and _nb == pool_fps([0]).shape[1], (\"E2-OWN-FP: FPNet\",\n"
     "                                                                                   fp_model_paths, _nb)\n"),
    ("    ours, blocks = fit_rankers(our_rank_path)\n",
     '    ours, blocks = fit_rankers(_ours_rows(our_rank_path, "sim_rank_rows_nofp_ours.npz"))   # E2-OWN-FP (kratosyan)\n'),
    ("    pvr, nfeat = fit_pv_rankers(pv_rank_path)\n",
     '    pvr, nfeat = fit_pv_rankers(_ours_rows(pv_rank_path, "rank_train_ours.npz"))   # E2-OWN-FP (kratosyan)\n'),
]
# PAIRTAIL с --e2-own-fp: строки — наши e2_pair_rows_ours.npz (путь из JSON), не megayak sim_rank_rows_fppair
E2OWN_PAIRTAIL = [
    ("(imranarif536 V44 PairTail через shafiquatali/casmi26-pub-dreams)\n",
     "(imranarif536 V44 PairTail через shafiquatali/casmi26-pub-dreams)\n"
     "# E2-OWN-FP (kratosyan): строки PairTail — наши e2_pair_rows_ours.npz (путь из ячейки E2-OWN-FP), не megayak\n"),
    ("pair_models, pair_blocks = fit_lambda_rankers(pair_rank_path)",
     'pair_models, pair_blocks = fit_lambda_rankers(_ours_rows(pair_rank_path, "e2_pair_rows_ours.npz"))'),
    ("pair_rank_path=E.find('sim_rank_rows_fppair.npz'), workers=", "pair_rank_path=E2_OWN['pair'], workers="),
    ("print('PAIRTAIL: engine and runner patched', flush=True)\n",
     "print('PAIRTAIL: engine and runner patched', flush=True)\n"
     "rr = None   # E2-OWN-FP (kratosyan): ворота PairTail после Engine 2 читают stdout именно его раннера\n"),
]
# ворота PairTail (--e2-own-fp --pairtail): в конце ячейки Engine 2, вне try — мёртвый PairTail на наших строках (нет
# печати ворот, pair пуст → все молекулы baseline_only) роняет коммит, а не проходит молча с ENG без хвоста
E2OWN_PT_GATE_AT = "except Exception as e:\n    print('ENGINE FAILED -> v4g lists kept:', repr(e))\n"
E2OWN_PT_GATE = r'''# E2-OWN-FP (kratosyan): PairTail на наших строках обязан сработать — ворота раннера Engine 2 по его stdout (вне try:
# на скрытом прогоне входы те же, что на коммите): ровно одна печать ворот, закреплённых PairTail молекул > 0
_pt_gate = re.findall(r"^PAIRTAIL lambda gate \{'top1_locked_pair_tail': (\d+), 'baseline_only': (\d+)\}$",
                      rr.stdout if isinstance(getattr(rr, 'stdout', None), str) else '', re.M)
assert len(_pt_gate) == 1 and int(_pt_gate[0][0]) > 0, ('E2-OWN-FP: PairTail не отработал на наших строках', _pt_gate)
print('E2-OWN-FP: PairTail gate top1_locked_pair_tail', _pt_gate[0][0], 'baseline_only', _pt_gate[0][1], flush=True)
'''
E2OWN_MANIFEST_ADD = ("               e2_own_fp=E2_OWN_FP_INFO,   # E2-OWN-FP (kratosyan): наши FPNet и строки ранкеров "
                      "Engine 2\n")
# описание Engine 2 (яч. 3), титры, атрибуция
E2OWN_DOC = [
    ("'''## 3. Engine 2: two-ranker engine (BIO + AFIX)\n",
     "'''## 3. Engine 2: two-ranker engine (BIO + AFIX) on our fingerprint models and ranker rows\n"),
    ("analog propagation, prvsiyan's fingerprint models and MetFrag-lite fragment matching.\n",
     "analog propagation, fingerprint models and MetFrag-lite fragment matching. The fingerprint models (single + merged) "
     "are ours: prvsiyan's FPNet architecture and his published training script (Apache-2.0), trained on our data "
     "preparation (`__FP__`); his own models are not attached.\n"),
    ("- **Ranking** blends two gradient-boosted rankers.\n",
     "- **Ranking** blends two gradient-boosted rankers__PT__, trained in the notebook on our simulated ranker rows "
     "(`__ROWS__`: __FILES__); prvsiyan's and megayak's rows are not attached.\n"),
]
E2OWN_CREDITS_PV = ("@prvsiyan — analog propagation, spectral matching and fingerprint models: https://www.kaggle.com/code/"
                    "prvsiyan/analog-propagation-casmi-2026-baseline (his fingerprint models and ranker rows are not used "
                    "in this fork: engine 2 runs FPNets of his architecture trained by us with his published training "
                    "script)\n")
E2OWN_ATTR_MEGAYAK = ("and megayak (two-ranker engine, simulated ranker rows `sim_rank_rows_nofp.npz`).",
                      "and megayak (two-ranker engine; the simulation recipe of its ranker rows, whose rows this build "
                      "does not use).")
E2OWN_ATTR = """- Engine 2 fingerprint models and ranker rows (this build): ours. FPNet single + merged of prvsiyan's architecture
  (__MODELS__ from `__FP__`), trained with his published training script
  (`analog-propagation-casmi-2026-baseline`, Apache-2.0) on our data preparation. Ranker rows: our simulation of this
  engine on train.parquet after the simulation recipe of megayak's `casmi26-simulated-ranker-rows`, their FP columns
  from our holdout FPNets (out of fold):
  __FILES__ from `__ROWS__`.__PT__
"""
E2OWN_ATTR_PT = ("\n  PairTail ranker (this build): imranarif536's V44 PairTail (via shafiquatali/casmi26-pub-dreams), trained "
                 "on our rows.")

# ---- шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8) --------------------------------------------------
# GL-COVERED (L0a, --gl-covered-only final): перестановка групп одной формулы в финальном слиянии двигает только членов
# со скором симулятора. Два места финального слияния E006 переставляют группы: ячейка оверлея metric_identity_fusion
# (её выход — контроль E004) и rerank_row оверлея E005–E007, который этот контроль восстанавливает (ice_fallback=False,
# assert на совпадение) и строит вариант. Правятся оба, иначе восстановление контроля падает. Функция — своя ячейка
# перед оверлеем (gl_fuse там может быть не импортирован: GLACIER упал → GL пуст, ветка не вызывается).
# T14 (docs/icr-design.md): ячейка написана заново по поведенческой спецификации, арифметика — casmi.glr.fuse (_z, _value,
# _clean; тесты — векторы tests/fixtures/t14 и оракул на glr). Прежний текст (sha256 GLC_CELL_OLD_SHA256) остался только
# в исторических сборках artifacts/kaggle; тесты побайтности нормируют его этим хэшем.
GLC_CELL_OLD_SHA256 = "50d2b57d9777394e6bcecd3f7e4d2115ddf267458d838d4cec96ccce19e42131"
GL_COVERED_CELL = '''\
# GL-COVERED (kratosyan, --gl-covered-only final; docs/isomer-combiner-plan.md §8, T14 docs/icr-design.md): в финальном
# слиянии группа одной формулы переставляется только среди членов со скором симулятора (GLACIER или запасной ICEBERG),
# по их же слотам; члены без скора стоят на месте. Арифметика — та же, что у casmi.glr.fuse (_z, _value, _clean), но
# только stdlib: ячейка не трогает gl_fuse / ice_fuse ноутбука (при упавшем GLACIER модуля может не быть).
import math as _gc_math

GL_COVERED_ONLY = 'final'
GL_COVERED_STATS = {}   # тег вызова -> {'calls', 'groups', 'partial_groups', 'uncovered_kept'}, теги по первому вызову


def _gc_z(xs):
    """z-нормировка, побитно = casmi.glr.fuse._z. Годны экземпляры int / float с конечным значением; при < 2 годных
    или разбросе не > 0 — все нули, иначе (x - среднее) / разброс у годных и 0.0 у прочих. Среднее и сумма квадратов —
    встроенным sum (в CPython >= 3.12 компенсированный), квадрат — оператором ** 2 (переполнение — OverflowError)."""
    out = [0.0] * len(xs)
    ok = [(at, float(x)) for at, x in enumerate(xs) if isinstance(x, (int, float)) and _gc_math.isfinite(x)]
    cnt = len(ok)
    if cnt < 2:
        return out
    mu = sum([x for _, x in ok]) / cnt
    sd = _gc_math.sqrt(sum([(x - mu) ** 2 for _, x in ok]) / (cnt - 1))
    if sd > 0:
        for at, x in ok:
            out[at] = (x - mu) / sd
    return out


def _gc_sim(sim, at, cands, alt_keys):
    """Очищенный скор симулятора позиции at или None. dict — по кандидату, при None и заданных alt_keys — по ключу;
    иначе последовательность по позиции. float(); TypeError / ValueError и нефинитное значение -> None."""
    if isinstance(sim, dict):
        got = sim.get(cands[at])
        if got is None and alt_keys is not None:
            got = sim.get(alt_keys[at])
    else:
        got = sim[at] if at < len(sim) else None
    if got is None:
        return None
    try:
        got = float(got)
    except (TypeError, ValueError):
        return None
    return got if _gc_math.isfinite(got) else None


def _rerank_covered(cands, alt_keys, base, labels, sim, lam, top_n=None, tag='final'):
    """Перестановка order (order[слот] = индекс кандидата) по группам одной метки среди первых top_n позиций:
    fused = z(base по группе) + lam * z(скор симулятора по группе); переставляются только покрытые члены (>= 2 в
    группе) по (-fused, номер в группе) на слотах покрытых. Пустой список или ложный sim — тождество без счётчиков."""
    size = len(cands)
    order = list(range(size))
    if size == 0 or not sim:
        return order
    st = GL_COVERED_STATS.setdefault(tag, {'calls': 0, 'groups': 0, 'partial_groups': 0, 'uncovered_kept': 0})
    st['calls'] += 1
    lim = size if top_n is None else min(int(top_n), size)
    by_label = {}
    for at in range(lim):
        by_label.setdefault(labels[at], []).append(at)
    for members in by_label.values():
        if len(members) < 2:
            continue
        sv = [_gc_sim(sim, at, cands, alt_keys) for at in members]
        hit = [k for k, v in enumerate(sv) if v is not None]
        if len(hit) < 2:
            continue
        zb = _gc_z([base[at] for at in members])
        zs = _gc_z(sv)
        w = float(lam)
        mix = [zb[k] + (w * zs[k]) for k in range(len(members))]
        ranked = sorted(hit, key=lambda k: (-mix[k], k))
        for k_slot, k_new in zip(hit, ranked):
            order[members[k_slot]] = members[k_new]
        st['groups'] += 1
        if len(hit) < len(members):
            st['partial_groups'] += 1
            st['uncovered_kept'] += len(members) - len(hit)
    return order


print('GL-COVERED-ONLY:', GL_COVERED_ONLY, '(final fusion: overlay + rerank_row)', flush=True)
'''
GLC_OVERLAY_OLD = ("            _order = gl_fuse.rerank_multi(_candidates, _keys, _scores,\n"
                   "                [_form2(s) for s in _candidates], [{}, _gl], [ICE_LAM, GL_LAM], "
                   "top_n=len(_candidates))\n")
GLC_OVERLAY_NEW = ("            _order = _rerank_covered(_candidates, _keys, _scores,   "
                   "# GL-COVERED (kratosyan): только покрытые\n"
                   "                [_form2(s) for s in _candidates], _gl, GL_LAM, tag='overlay')\n")
GLC_GL_OLD = '''            order = scope["gl_fuse"].rerank_multi(
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                [{}, gl],
                [scope["ICE_LAM"], scope["GL_LAM"]],
                top_n=len(candidates),
            )
'''
GLC_GL_NEW = '''            # GL-COVERED (kratosyan): двигаются только члены группы со скором GLACIER (контроль — как оверлей)
            order = scope["_rerank_covered"](
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                gl,
                scope["GL_LAM"],
                tag="final" if ice_fallback else "control",
            )
'''
GLC_ICE_OLD = '''            order = scope["ice_fuse"].rerank(
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                ice,
                lam=scope["ICE_LAM"],
                top_n=len(candidates),
            )
'''
GLC_ICE_NEW = '''            # GL-COVERED (kratosyan): запасной ICEBERG — тоже только покрытые члены группы
            order = scope["_rerank_covered"](
                candidates,
                keys,
                scores,
                [scope["_form2"](s) for s in candidates],
                ice,
                scope["ICE_LAM"],
                tag="ice_final",
            )
'''
FACTORIAL_CALL = "FACTORIAL_REPORT = _factorial_entry(globals())\n"
GLC_STATS_PRINT = ("print('GL-COVERED-ONLY stats (overlay = control):', GL_COVERED_STATS, flush=True)   "
                   "# GL-COVERED (kratosyan)\n")
# FILL-EMPTY-OURS (L0b, --fill-empty-ours): строка без Engine 2 и без настоящих кандидатов (только заглушка 'CCO') при
# непустом OURS[mid] → OURS[mid][:25] (safe_extend: дедупликация по ключу метрики). В ветке no_engine rerank_row (только
# вариант, ice_fallback=True: контроль E004 восстанавливается как был) и последней ячейкой — после rank2, перед итоговым
# submission.csv. На псевдотесте E006 это p_630d20 (ENG пуст, у OURS 2 кандидата): +0.0071.
FILL_CONST = ("FILL_EMPTY_OURS = True   # FILL-EMPTY-OURS (kratosyan, docs/isomer-combiner-plan.md §8b): "
              "ветка no_engine в rerank_row\n\n\n")
FILL_NOENG_OLD = '''        if mid not in scope["PREFUSION_LISTS"] or not engine or not engine.get("smiles"):
            return original, audit
'''
FILL_NOENG_NEW = '''        if mid not in scope["PREFUSION_LISTS"] or not engine or not engine.get("smiles"):
            if (ice_fallback and scope.get("FILL_EMPTY_OURS")
                    and not [s for s in original if s.strip() and s.strip() != "CCO"]):
                # FILL-EMPTY-OURS (kratosyan): ни Engine 2, ни настоящих кандидатов (только заглушка 'CCO') — наш
                # список OURS[:25] (дедупликация по ключу метрики); не в контроле E004 (ice_fallback=False)
                _fill = scope["safe_extend"](list(scope.get("OURS", {}).get(mid) or [])[:25], [])
                if _fill:
                    original = _fill
                    audit["fill_ours"] = True
            return original, audit
'''
FILL_REPORT = '            "fill_ours_rows": sum(bool(a.get("fill_ours")) for a in audits),\n'
FILL_GUARD_CELL = r"""# FILL-EMPTY-OURS (kratosyan, docs/isomer-combiner-plan.md §8b): предохранитель перед итоговым submission.csv
# (после хеджа rank2, если он есть). Строка активной молекулы без настоящих кандидатов (только заглушка 'CCO') при
# непустом нашем списке OURS[mid] получает OURS[mid][:25] (safe_extend финального прохода: дедупликация по ключу
# метрики). Идемпотентно: строки, заполненные в ветке no_engine финального слияния, здесь уже не пустые.
_fe = pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
_fe_act = set(te.molecule_id.astype(str))
_fe_out, fill_ours_rows = [], 0
for _m, _s in zip(_fe.molecule_id, _fe.smiles):
    _ours = OURS.get(str(_m)) if str(_m) in _fe_act else None
    if _ours and not [t for t in str(_s).split(';') if t.strip() and t.strip() != 'CCO']:
        _f = safe_extend(list(_ours)[:25], [])
        if _f:
            _s, fill_ours_rows = ';'.join(_f), fill_ours_rows + 1
    _fe_out.append((_m, _s))
if fill_ours_rows:
    _fe2 = pd.DataFrame(_fe_out, columns=['molecule_id', 'smiles'])
    assert list(_fe2.molecule_id) == list(_fe.molecule_id) and _fe2.molecule_id.is_unique
    assert _fe2.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
    _fe2.to_csv('submission.csv', index=False)
print('FILL-EMPTY-OURS: fill_ours_rows', fill_ours_rows, '(final guard) |',
      (globals().get('FACTORIAL_REPORT') or {}).get('fill_ours_rows'), 'in the final fusion (no_engine)', flush=True)
"""
PSEUDO_DUMP_L0_OLD = "             consts=dict(ALPHA=ALPHA, KRR=KRR, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM, LIB_TAU=LIB_TAU,\n"
PSEUDO_DUMP_L0_NEW = PSEUDO_DUMP_L0_OLD + ("                         GL_COVERED_ONLY=globals().get('GL_COVERED_ONLY'), "
                                          "FILL_EMPTY_OURS=globals().get('FILL_EMPTY_OURS'),\n")
GLC_ALL_ERR = ("--gl-covered-only all не реализован: перестановки уровня BASE в E006 не сводятся к одному скору "
               "симулятора — gl_rerank (яч. ICEBERG/GLACIER) слагает [ice, gl] (покрытие по двум скорам в плане не "
               "определено), BASE_ICE = False (ветка BASE мертва), список PubChem переставляется только при PC ≠ {} "
               "(в чистой сборке без --pc-ours его нет). Измерено только 'final'.")

# ---- N1A / N1-челленджер (docs/public-notebooks-2026-10-23.md §2, §5 п. 1) ----------------------------------------
# N1A — seyitkaangunes/casmi26-e006-n1a-cc-by-chebi-lb-0-452 (яч. 29, автор), дословно как ahmedberatozer/casmi26-v15-n1a
# (яч. 21): блок «# ---- N1A_MCE … /N1A_MCE» и лог PubChem берутся из скачанного .ipynb (только разбор JSON), sha256 —
# пины ниже; остаток ячейки обязан совпасть с ячейкой ICE/GLACIER нашего E006. Челленджер — flexonafft
# casmi26-closing-the-evidence-gap v47 (версию и scriptVersionId 360486019 называют ahmed v22 яч. 0 / 21 / 33 и dmitrii
# яч. 33 / 72; наша локальная копия flexonafft — более поздняя исследовательская), строки — дословно
# ahmedberatozer/casmi26-v22-n1-challenger (яч. 21 / 33; то же у dmitriigluzdov с V16 — по ahmed v22 яч. 0; номера ячеек
# 55 / 66 — по локальной копии V24). Лицензии: своей лицензии на добавленный код никто из них не объявляет (seyit и
# flexonafft: upstream-код и датасеты — под своими лицензиями); «declares Apache-2.0» — фраза унаследованной ячейки
# credits E006 (seyit / v15 / v22 яч. 3, flexonafft, dmitrii яч. 36) про ноутбук-источник; Apache-2.0 по умолчанию для
# публичных ноутбуков Kaggle — сверено на страницах 25.10 (seyit, ahmed v15 / v22, flexonafft v47, а для гейта pc465 — sanpier,
# dmitrii, hailonglv: «released under the Apache 2.0 open source license»; тексты в ноутбуке не меняли, чтобы собранные c13–c16
# воспроизводились побайтно — обновить вместе с версией со своим раннером, docs/c-line-plan-2026-10-25.md §4). Правки блока (n1a_edits, каждая — ровно одно вхождение): N1-BUDGET
# (--n1-budget), N1-JOINT (--n1-joint), N1-GAP-GUARD (с --ours-gap-beta; только вместе с --n1-joint: до драйвера, после
# него, real в строке драйвера и в финале — ветка по окну 40), N1-SOFT и N1-LOG (всегда). Новых входов Kaggle нет: casmi26-glacier / casmi26-iceberg уже
# подключены (CLEAN_ALLOWED SIM-1/2).
N1A_SRC_DEFAULT = config.PROJECT_ROOT / "artifacts" / "kaggle" / "n1_src" / "v15" / "casmi26-v15-n1a.ipynb"
N1A_BLOCK_START, N1A_BLOCK_END = "# ---- N1A_MCE ", "# ---- /N1A_MCE "
N1A_BLOCK_SHA256 = "3fb837bc9c30e23f28ffaf2b6e347444c058fce877c1c8180502d923c16aa395"
N1A_PCLOG_SHA256 = "78bc4ddf31cff7a54631b0e5fc0934341e144873c637f5447557264969ad2dd9"
N1A_LITERAL_SHA256 = {"N1_CORE_SRC": "f7a3b8cd8802a7ba3b69a297603241784a63c069044cf7bd6efda7d68cc8fdfa",
                      "N1_DRIVER_SRC": "e919a154b57bda5a52573481348e38d8b4e7c97883532ea5b385bc3cb6f98502"}
N1A_AT_GLFAIL = "    print('GL FAILED -> v4g behaviour (ICE only):', repr(e), flush=True)\n"
N1A_AT_GLOF = "def gl_of(m):\n"
N1A_AT_ICESTATS = "print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')\n"
N1A_AT_GLSTATS = "print('GL rerank stats', gl_stats, f'{time.time()-T0:.0f}s')\n"
N1A_DOC_AT = "- **GLACIER uses [M+H]+ spectra only.** Restricting it this way added +0.006 on the leaderboard.\n"
N1A_HEADER = """# N1A (kratosyan, флаг --n1a; docs/public-notebooks-2026-10-23.md §2): блок до «# ---- /N1A_MCE» — дословно из
# ahmedberatozer/casmi26-v15-n1a, яч. 21 (= seyitkaangunes/casmi26-e006-n1a-cc-by-chebi-lb-0-452, яч. 29: автор N1A;
# glb_core.py / glb_driver.py — его бенч kdev_glbench_n1, sha256 сверяется в try). Своей лицензии на код N1A seyit и
# ahmed не объявляют (у seyit: upstream-код и датасеты — под своими лицензиями); «declares Apache-2.0» в их яч. 3 —
# унаследованная ячейка credits E006 про ноутбук-источник; Apache-2.0 по умолчанию для публичных ноутбуков Kaggle — не
# сверено. GLACIER — ms-pred (MIT), пакет casmi26-glacier ahmedberatozer. Правки сборщика помечены: N1-SOFT (сбой N1 и на
# коммите — только лог), N1-JOINT (челленджер flexonafft v47 по ahmedberatozer/casmi26-v22-n1-challenger), N1-GAP-GUARD,
# N1-BUDGET, N1-LOG.
"""
N1A_BUDGET_OLD = "N1_BUDGET = 1200.0 if IS_RERUN else 600.0\n"
N1A_BUDGET_NEW = "N1_BUDGET = {budget!r} if IS_RERUN else 600.0   # N1-BUDGET (kratosyan): v15 — 1200 с\n"
N1J_CONFIG = ("N1_COMPLEMENT = True\n",                   # v22 яч. 21, стр. 159–161 (дословно)
              "# Challenger route: flexonafft, casmi26-closing-the-evidence-gap v47 (v22).\n"
              "N1_COMPLEMENT = False\n"
              "print('[N1 challenger] configuration: N1_COMPLEMENT=False; real [M+H]+ stays on H1', flush=True)\n")
N1G_CONFIG_AT = ("N1_ICE_DROPPED = set()           # N1 molecules left to E006's ICE fallback by the complement filter\n")
N1G_CONFIG = '''# N1-GAP-GUARD (kratosyan): в этой сборке у молекул без GLACIER и без конечных ICE голосует наш список OURS (ветка
# ours_gap в rerank_row, --ours-gap-beta). Прокси-GL увёл бы N1-молекулу без конечного скора ICE из ours_gap в glacier
# (или в unrescored, если словаря ICE нет) — без замера; публичный N1A там дал ≈0 (ahmed v14 → v15, guhongbin v494).
# Прокси-GL остаётся только у N1-молекул с конечным ICE где-либо в словаре (как proxy_covered_with_finite_ice v22) —
# подмножество, где челленджер дал +0.008; N1-молекулы без конечного ICE — как в сборке без N1. Фильтр — до драйвера
# (GPU-бюджет только им) и после него (страховка). В финале (rerank_row) у N1-строки без конечного ICE в окне 40 прокси-GL
# снимается: ветка та же, что в c12 / m12 (ours_gap / запасной ICE). Но список PubChem (ниже) и слияние яч. 19 прокси
# уже видели, как у v22, — входной список такой строки может отличаться от c12 / m12 (гибрид, отдельно не замерен).
N1_GAP_GUARD, N1_GAP_LEFT = True, set()
def n1_gap_guard(scores, ice_scores):
    """N1-GAP-GUARD: обратное n1_complement -> (оставленные {mid: тот же словарь} с конечным ICE, ушедшие {mid})."""
    nonfinite, finite = n1_complement(scores, ice_scores)
    return {m: v for m, v in scores.items() if m in finite}, set(nonfinite)
'''
N1G_PRE_AT = "    _n1_run = _n1_items + _n1_x_items\n"
N1G_PRE = '''    if N1_GAP_GUARD:                     # N1-GAP-GUARD (kratosyan) до драйвера: GPU-бюджет — только N1-молекулам с конечным ICE
        #                                  (на упоре в бюджет драйвер оставляет целые чанки — молекулы позже по порядку
        #                                  теряли бы прокси ради отброшенных ниже); N1_MIDS / N1_STATS — по всем N1-молекулам
        _n1_gk, N1_GAP_LEFT = n1_gap_guard({str(it['mid']): it for it in _n1_items}, ICE_SCORES)
        print(f"[N1] gap guard before the driver: N1 molecules {len(_n1_items)} | no finite ICE score -> not sent, left "
              f"as before (OURS-gap / unrescored) {len(N1_GAP_LEFT)} | sent {len(_n1_gk)}", flush=True)
    _n1_run = [it for it in _n1_items if not N1_GAP_GUARD or str(it['mid']) in _n1_gk] + _n1_x_items
'''
N1G_DRVLOG = ("    print(f\"[N1] driver: status {N1_DRV.get('status')} | molecules sent {len(_n1_run)} (real {len(_n1_items)}, "
              "synthetic \"\n",
              "    print(f\"[N1] driver: status {N1_DRV.get('status')} | molecules sent {len(_n1_run)} (real \"   # N1-GAP-GUARD\n"
              "          f\"{len(_n1_run) - len(_n1_x_items)} of {len(_n1_items)} N1, synthetic \"   # (kratosyan): real — после стража\n")
N1G_FILTER_AT = '    _n1_health = (f"N1 OK: '
N1G_FILTER = '''    if N1_GAP_GUARD:                     # N1-GAP-GUARD (kratosyan) после драйвера: страховка (ждём 0 ушедших — не посланные
        #                                  до драйвера скоров не имеют); на коммите — упражнение на синтетике (только лог)
        _n1_g0 = len(_n1_real)
        _n1_real, _n1_gl = n1_gap_guard(_n1_real, ICE_SCORES)
        N1_GAP_LEFT = set(N1_GAP_LEFT) | _n1_gl
        print(f"[N1] gap guard: N1 molecules with GL scores {_n1_g0} | no finite ICE score -> left as before "
              f"(OURS-gap / unrescored) {len(_n1_gl)} | kept (finite ICE) {len(_n1_real)}", flush=True)
        if not IS_RERUN:
            try:                         # как упражнение complement у v15: копия 'n1x:<mid>' со словарём ICE <mid> ЭТОГО
                #                          коммита — проверка формата ICE_SCORES Kaggle для фильтра (без assert: kept 0 или
                #                          сбой здесь — verdict DEGRADED в N1_REPORT / run_manifest)
                _n1_xi = {m: (ICE_SCORES.get(m.split(':', 1)[1]) if isinstance(ICE_SCORES, dict) else None) for m in N1X_GL}
                _n1_xk, _n1_xd = n1_gap_guard(N1X_GL, _n1_xi)
                N1X_STATS['gap_guard'] = dict(synthetic=len(N1X_GL), source_ice_dicts=sum(isinstance(v, dict) and bool(v)
                                                                                      for v in _n1_xi.values()),
                                              kept=len(_n1_xk), left=len(_n1_xd))
                print(f"[N1X] gap guard exercise: synthetic N1 molecules with GL {len(N1X_GL)} | source ICE dicts "
                      f"{N1X_STATS['gap_guard']['source_ice_dicts']} | finite ICE -> kept {len(_n1_xk)} | left "
                      f"{len(_n1_xd)}", flush=True)
            except Exception as e:
                N1X_STATS['gap_guard'] = dict(error=repr(e)[:300])
                print('[N1X] gap guard exercise failed (log only):', repr(e), flush=True)
'''
N1S_OLD = ("    print('[N1] FAILED -> H1 behaviour (no N1 GL scores):', repr(e)[:600], flush=True)\n"
           "    if not IS_RERUN:\n"
           "        raise\n")
N1S_NEW = ("    print('[N1] FAILED -> H1 behaviour (no N1 GL scores):', repr(e)[:600], flush=True)\n"
           "    # N1-SOFT (kratosyan): у seyit / ahmed здесь `if not IS_RERUN: raise` (коммит падал). У нас сбой N1 — и assert'ы\n"
           "    # синтетики коммита — только в лог: на этом прогоне молекулы без прокси (= сборка без N1), ноутбук идёт дальше.\n"
           "    # assert'ы коммита на скоринге не исполняются: «N1 FAILED» коммита не выключает N1 на скрытом тесте (кроме\n"
           "    # пустого GLACIER H1 и sha встроенных модулей) — такую сборку не сабмитить (ворота: verdict OK в строке N1A)\n")
N1A_END_AT = "\n" + N1A_BLOCK_END
N1J_COVERAGE = """try:                                     # counts distinguish selected proxies from retained forward scores (log only)
    N1_CHALLENGER_COVERAGE = dict(
        complement=bool(N1_COMPLEMENT), eligible_molecules=len(N1_MIDS),
        proxy_covered_molecules=len(N1_GL_MIDS),
        proxy_covered_with_finite_ice=sum(n1_ice_finite(ICE_SCORES.get(str(m), {})) > 0
                                           for m in N1_GL_MIDS),
        real_h_molecules_skipped=int(N1_STATS.get('with_H', 0)), health=N1_HEALTH)
    print('N1_CHALLENGER_COVERAGE', json.dumps(N1_CHALLENGER_COVERAGE), flush=True)
except Exception as e:
    print('[N1 challenger] coverage log failed (log only):', repr(e), flush=True)
"""
N1A_LOG = """try:                                     # N1-LOG (kratosyan): сводка N1 одной строкой, N1_REPORT -> run_manifest.json (только лог)
    # verdict: «N1 OK» в N1_HEALTH (строка v15) пишется и при сбое / бюджете / kill драйвера на скоринге (assert статуса —
    # только на коммите), поэтому ворота — OK = N1 OK, драйвер ok (или нечего скорить) и упражнение стража коммита
    # (N1-GAP-GUARD, только коммит) оставило > 0 синтетических; иначе при N1 OK — DEGRADED. Упражнение с kept 0 или его
    # сбой = формат / ключи ICE_SCORES или ICE без конечных скоров: на скоринге страж не послал бы драйверу ни одной
    # N1-молекулы, и N1 молча ничего не делал бы при «нечего скорить»
    _n1_dok = N1_DRV.get('status') in ('ok', 'nothing to score')
    _n1_gx = (globals().get('N1X_STATS') or {}).get('gap_guard')
    _n1_gxok = not _n1_gx or _n1_gx.get('kept', 0) > 0
    N1_REPORT = dict(verdict=('OK' if _n1_dok and _n1_gxok else 'DEGRADED') if str(N1_HEALTH).startswith('N1 OK')
                     else 'FAILED',
                     driver_ok=_n1_dok, gap_guard_exercise=_n1_gx, gap_guard_exercise_ok=_n1_gxok,
                     health=N1_HEALTH, complement=bool(N1_COMPLEMENT), gap_guard=bool(globals().get('N1_GAP_GUARD')),
                     budget=float(N1_BUDGET), stats=dict(N1_STATS), eligible=len(N1_MIDS), gl_scored=len(N1_GL_MIDS),
                     complement_dropped=len(N1_ICE_DROPPED), gap_left=len(globals().get('N1_GAP_LEFT') or ()),
                     driver={k: N1_DRV.get(k) for k in ('status', 'n_mols', 'n_mols_done', 'n_spec', 'n_spec_covered',
                                                        'n_spec_merged', 'n_pred', 'n_pred_fail', 'seconds')})
    N1_REPORT = json.loads(json.dumps(N1_REPORT, default=str))   # JSON-безопасно: run_manifest.json пишется вне try
    _n1_gxs = ('' if not _n1_gx else f"; commit gap guard exercise FAILED {_n1_gx['error']}" if 'error' in _n1_gx
               else f"; commit gap guard exercise kept {_n1_gx.get('kept')} of {_n1_gx.get('synthetic')}")
    print(f"N1A: blind molecules {N1_STATS.get('blind', 0)} (with NH4/WL spectra {N1_STATS.get('blind_nh4_wl', 0)}) | "
          f"proxies built {N1_STATS.get('proxies', 0)} for {N1_STATS.get('n1', 0)} molecules (NH4p "
          f"{N1_STATS.get('NH4p', 0)}, WLp {N1_STATS.get('WLp', 0)}, empty after the cut {N1_STATS.get('proxy_empty', 0)}) | "
          f"driver {N1_DRV.get('status')} done {N1_DRV.get('n_mols_done')}/{N1_DRV.get('n_mols')} in "
          f"{N1_DRV.get('seconds')}s | GL-scored {len(N1_GL_MIDS)} of {len(N1_MIDS)} (complement dropped "
          f"{len(N1_ICE_DROPPED)}, gap guard left {N1_REPORT['gap_left']}{_n1_gxs}) | verdict {N1_REPORT['verdict']} | "
          f"{N1_HEALTH}", flush=True)
except Exception as e:
    N1_REPORT = dict(verdict='FAILED', health=f'N1 report failed: {e!r}')
    print('[N1] report failed (log only):', repr(e), flush=True)
"""
N1A_MANIFEST_ADD = "               n1=globals().get('N1_REPORT'),   # N1A (kratosyan): здоровье и счётчики N1\n"
# --n1-joint в финале (_factorial_entry, rerank_row / run_overlay): правки v22 яч. 33 (дословно, кроме двух наших ключей
# отчёта); вызов перестановки — `[{}, gl]` c-линии или GLC_GL_NEW m-линии (--gl-covered-only final, после patch_l0)
N1J_AUDIT_AT = '            "fallback_changed_top1": False,\n'
N1J_AUDIT = ('            "n1_proxy": mid in scope.get("N1_GL_MIDS", set()),\n'
             '            "joint_ice_proxy_gl": False,\n')
N1J_CMT = ("            # Preserve v80's exact GL-present gate and GL-only score arguments.\n",
           "            # flexonafft v47: joint ICE + proxy GL only on N1 treatment rows.\n"
           "            # ice_fallback=False still rebuilds the exact E004 GL-only control.\n")
N1J_GL = ("                [{}, gl],\n",
          '                [ice if ice_fallback and mid in scope.get("N1_GL_MIDS", set()) else {}, gl],\n')
_glc = GLC_GL_NEW.splitlines(keepends=True)
N1J_GLC_NEW = (_glc[0]
               + '            if ice_fallback and mid in scope.get("N1_GL_MIDS", set()):\n'
               + '                # N1-JOINT (kratosyan): N1-строка варианта — совместно ICE + прокси-GL, арифметика челленджера\n'
               + '                # flexonafft v47 / ahmedberatozer v22 (gl_fuse.rerank_multi, непокрытым z = 0); контроль E004 и\n'
               + '                # прочие строки — covered-only, как оверлей\n'
               + '                order = scope["gl_fuse"].rerank_multi(\n'
               + '                    candidates,\n                    keys,\n                    scores,\n'
               + '                    [scope["_form2"](s) for s in candidates],\n'
               + '                    [ice, gl],\n                    [scope["ICE_LAM"], scope["GL_LAM"]],\n'
               + '                    top_n=len(candidates),\n                )\n'
               + '            else:\n' + textwrap.indent("".join(_glc[1:]), "    "))
del _glc
N1J_BRANCH_AT = '            audit["branch"] = "glacier"\n'
N1J_BRANCH = '            audit["joint_ice_proxy_gl"] = bool(ice_fallback and audit["n1_proxy"])\n'
# N1-GAP-GUARD в финале (с --ours-gap-beta): фильтр ячейки ICE/GLACIER считает конечные ICE по всему словарю молекулы
# (и кандидаты списка PubChem вне окна), ветка ours_gap — только в окне 40 (_finite_coverage). Выравнивается только ветка
# финала: first (PREFUSION_LISTS после переставленного прокси списка PubChem) и original (слияние яч. 19) прокси уже видели
N1G_WIN_AT = "        before = list(candidates)\n"
N1G_WIN = '''        if (ice_fallback and gl and scope.get("N1_GAP_GUARD") and audit["n1_proxy"]
                and not _finite_coverage(ice, candidates, keys)):
            # N1-GAP-GUARD (kratosyan), окно: у N1-строки варианта конечные ICE только вне окна — прокси-GL здесь не берём:
            # ветка та же, что в c12 / m12 (ours_gap / запасной ICE). first / original (список PubChem, слияние яч. 19)
            # прокси уже видели, как у v22, — строка может отличаться от c12 / m12. Контроль E004 (ice_fallback=False) не
            # трогаем
            gl = {}
            audit["n1_gap_window"] = True
'''
N1J_REP_AT = '            "same_run_control_reconstructed": True,\n'
N1J_REP_ADD = '''            "n1_challenger": {
                "complement": bool(scope.get("N1_COMPLEMENT", True)),
                "proxy_covered_molecules": len(scope.get("N1_GL_MIDS", set())),
                "joint_rerank_rows": sum(a["joint_ice_proxy_gl"] for a in audits),
                "joint_finite_ice_rows": sum(a["joint_ice_proxy_gl"] and a["ice_finite_count"] > 0 for a in audits),
                "joint_finite_both_rows": sum(a["joint_ice_proxy_gl"] and a["ice_finite_count"] > 0
                                              and a["gl_finite_count"] > 0 for a in audits),
                # N1-JOINT (kratosyan): ветки N1-строк варианта (ждём glacier / no_engine) и N1-GAP-GUARD (gap_window_rows —
                # N1-строки, у которых прокси-GL снят в финале: конечные ICE только вне окна; ветка как в c12 / m12)
                "gap_guard": bool(scope.get("N1_GAP_GUARD")),
                "gap_window_rows": sum(bool(a.get("n1_gap_window")) for a in audits),
                "n1_rows_by_branch": {b: sum(a["n1_proxy"] and a["branch"] == b for a in audits) for b in
                                      ("glacier", "ours_gap", "ice_fallback", "unrescored", "no_engine", "placeholder")},
            },
'''
N1J_FV_AT = '        print("FACTORIAL_VERIFICATION", json.dumps(report))\n'
N1J_FV = '        print("N1_CHALLENGER_FINAL", json.dumps(report["n1_challenger"]), flush=True)\n'

# ---- --bio-src: ChEBI / LIPID MAPS пула Engine 2 (docs/public-notebooks-2026-10-16.md, п. 1; compliance E2-8) ---------
# Engine 2 (casmi_engine.build_pool) берёт bio_fp / bio_mass / bio_meta через find('bio_fp.npy') — самый короткий путь по
# всем датасетам, поэтому датасет заменяется на месте и двух сразу не бывает.
BIO_DATASETS = {"prvsiyan": "prvsiyan/chebi-lipidmaps-casmi26",           # CC BY-NC-SA 4.0 (share-alike — РИСК E2-8)
                "sergiomalv": "sergiomalv/casmi-chebi-lmsd-structures"}   # CC BY 4.0 со слов omerfarukmerey (не проверено)
BIO_BLOCK_OLD = '''    # ADDED: ChEBI + LIPID MAPS (prvsiyan/chebi-lipidmaps-casmi26), same 6,930-bit packed fingerprints
    bd = os.path.dirname(find("bio_fp.npy")); bm = pickle.load(open(os.path.join(bd, "bio_meta.pkl"), "rb"))
    bkeys = np.asarray(bm["keys"], dtype=object); bnew = ~pd.Series(bkeys).isin(set(co_keys)).values
    co_fp = np.vstack([co_fp, np.load(os.path.join(bd, "bio_fp.npy"))[bnew]])
    co_mass = np.concatenate([co_mass, np.load(os.path.join(bd, "bio_mass.npy"))[bnew]])
    co_keys = np.concatenate([co_keys, bkeys[bnew]])
    co_smi = np.concatenate([co_smi, np.asarray(bm["smiles"], dtype=object)[bnew]])
    log(f"+ ChEBI/LIPID MAPS {int(bnew.sum()):,} new structures")
'''
BIO_BLOCK_NONE = '''    # BIO-NONE (kratosyan, --bio-src none): без ChEBI / LIPID MAPS — пул Engine 2 = COCONUT + структуры train
    log("+ ChEBI/LIPID MAPS off (--bio-src none)")
'''
BIO_DOC_OLD = "- **Candidates** come from COCONUT, ChEBI/LIPID MAPS (BIO) and the training structures.\n"
BIO_DOC_NEW = {"sergiomalv": "- **Candidates** come from COCONUT, ChEBI/LIPID MAPS (BIO; in this fork from sergiomalv's "
                             "`casmi-chebi-lmsd-structures`) and the training structures.\n",
               "none": "- **Candidates** come from COCONUT and the training structures (ChEBI/LIPID MAPS, BIO, is off in "
                       "this fork).\n"}
BIO_ATTR_OLD = ("- Engine 2: prvsiyan (analog propagation, spectral matching, MetFrag-lite, COCONUT and ChEBI/LIPID MAPS "
                "candidate pools)\n  and megayak")
BIO_ATTR_NEW = {"sergiomalv": "- Engine 2: prvsiyan (analog propagation, spectral matching, MetFrag-lite, COCONUT candidate "
                              "pool),\n  sergiomalv (ChEBI/LIPID MAPS structures `casmi-chebi-lmsd-structures`, instead of "
                              "prvsiyan's)\n  and megayak",
                "none": "- Engine 2: prvsiyan (analog propagation, spectral matching, MetFrag-lite, COCONUT candidate pool; "
                        "ChEBI/LIPID MAPS\n  off in this build) and megayak"}
# имена, которые find() E006 / Engine 2 ищут по всем датасетам (самый короткий путь): в датасете sergiomalv их быть не должно
BIO_FIND_NAMES = ("MANIFEST.json", "coco_fp.npy", "coco_mass.npy", "coco_meta.pkl", "fp_bits.npy", "pc_lpmid.npy",
                  "pc_lsid.npy", "pc_mass.npy", "pc_off.npy", "pc_smiles.npy", "pool_fp.npy", "pool_lpmid.npy",
                  "pool_lsid.npy", "pool_meta.parquet", "ranker_0.pkl", "sample_submission.csv", "sim_rank_rows_nofp.npz",
                  "test.parquet", "train.parquet")
BIO_CHECK_CELL = r"""# BIO-SRC (kratosyan): ChEBI / LIPID MAPS пула Engine 2 — sergiomalv/casmi-chebi-lmsd-structures вместо
# prvsiyan/chebi-lipidmaps-casmi26 (CC BY-NC-SA 4.0; docs/public-notebooks-2026-10-16.md, п. 1); код Engine 2 тот же.
# Его find('bio_fp.npy'), как и прочие find() E006 / Engine 2, берёт самый короткий путь по всем датасетам: здесь должны
# быть bio_fp / bio_mass / bio_meta, не должно быть файлов с другими искомыми именами и второго датасета ChEBI / LIPID MAPS.
def _bio_dirs(slug):
    return sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                   for h in glob.glob(pat.format(s=slug)) if os.path.isdir(h)}, key=len)
_bio_h = _bio_dirs('casmi-chebi-lmsd-structures')
assert _bio_h, 'BIO-SRC: sergiomalv/casmi-chebi-lmsd-structures не подключён'
assert not _bio_dirs('chebi-lipidmaps-casmi26'), ('BIO-SRC: подключены оба датасета ChEBI / LIPID MAPS',
                                                  _bio_dirs('chebi-lipidmaps-casmi26'))
_bio_names = {os.path.basename(p) for p in glob.glob(os.path.join(_bio_h[0], '**', '*'), recursive=True)}
assert {'bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl'} <= _bio_names, ('BIO-SRC: нет bio_*', sorted(_bio_names))
_bio_clash = sorted(_bio_names & set(__FIND_NAMES__))
assert not _bio_clash, ('BIO-SRC: имена, которые find() ищет по всем датасетам', _bio_clash)
print('BIO-SRC: ChEBI/LIPID MAPS from', _bio_h[0], sorted(_bio_names), flush=True)
"""

# ---- --robust: воспроизводимость и надёжность без влияния на LB (docs/public-notebooks-2026-10-16.md, разд. 2) ---------
ROBUST_SEED_CELL = """# ROBUST (kratosyan): PYTHONHASHSEED=0 для всех подпроцессов ноутбука (Engine 2, OURS, PubChem-канал, ICEBERG /
# GLACIER): порядок обхода множеств строк в них один и тот же от прогона к прогону (как dmitriigluzdov, яч. 94). На сам
# процесс ядра не действует: его хеш-сид задан при запуске.
import os
os.environ['PYTHONHASHSEED'] = '0'
print('ROBUST: PYTHONHASHSEED =', os.environ['PYTHONHASHSEED'], flush=True)
"""
E2RANK2_ROBUST_HEAD = """# ROBUST (kratosyan): ячейка rank2 — в try/except (как E2R2 omerfarukmerey): при сбое submission.csv возвращается к
# выходу E006 (те же байты, что submission_e006.csv; копия в памяти — недописанный файл не подхватим); коммит после этого
# падает (баг виден сразу), скрытый прогон идёт дальше без rank2.
_e2r_prev = None
try:
    with open('submission.csv', 'rb') as _e2r_f:
        _e2r_prev = _e2r_f.read()
"""
E2RANK2_ROBUST_TAIL = """except Exception as _e2r_err:
    if _e2r_prev is not None:
        with open('submission.csv', 'wb') as _e2r_f:
            _e2r_f.write(_e2r_prev)
    print('E2RANK2 FAILED -> E006 submission.csv restored:', repr(_e2r_err), flush=True)
    if not IS_RERUN:
        raise
"""
# аддукт объединённого спектра: max(set(...)) при равенстве частот зависит от хеш-сида (dmitriigluzdov, engine.py)
ADDUCT_TIE_RE = re.compile(r"max\(set\(adducts\),(\s*)key=adducts\.count\)")

ATTRIBUTION = """
## Attribution

- Base notebook: canqiang/casmi26-e006-window-40-ice-fallback-true and the public notebooks it builds on or that this fork
  adds: flexonafft, obstacledeveloper, samanyu1808, antriksharya, seyitkaangunes, prvsiyan, megayak (code under
  Apache-2.0; their credit cells are kept below).
- Engine 2: prvsiyan (analog propagation, spectral matching, MetFrag-lite, COCONUT and ChEBI/LIPID MAPS candidate pools)
  and megayak (two-ranker engine, simulated ranker rows `sim_rank_rows_nofp.npz`).
- ahmedberatozer: candidate pool `casmi26-v2-pool` (train.parquet + COCONUT) and PubChem structure store (data); his
  `casmi` / `fe_v4` code (engine 1) is MIT since 2026-10-13. ICEBERG/GLACIER inference packages `casmi26-iceberg` /
  `casmi26-glacier`, repackaged by ahmedberatozer; the licence of their wrapper code (ice_runner, fuse, gl_runner, shim)
  is not stated (being clarified).
- ICEBERG and GLACIER models: ms-pred (coleygroup, https://github.com/coleygroup/ms-pred, commit 708148c2, MIT). The
  checkpoints in `casmi26-iceberg` / `casmi26-glacier` are presented by ahmedberatozer as the ms-pred MassSpecGym models;
  their tensor equality with the official ms-pred checkpoints is being verified (originals: Dropbox shares from the
  ms-pred README, `kwm35ih8tlfnshfrcq8ot`: ICEBERG msg_all gen/inten, `ta99j0mp1w7qzek5zvy3w`: GLACIER_checkpoint.zip;
  training recipes `configs/iceberg/msg_all`, `run_scripts/iceberg/msg_all/run_all.sh`,
  `run_scripts/glacier/01_train_joint.sh`). ICEBERG: Goldman et al., Anal. Chem. 2024; Wang et al. 2025, bioRxiv
  10.1101/2025.05.28.656653. GLACIER: Wang, Wang, Coley 2026, arXiv:2606.29161. MassSpecGym: Bushuiev et al.,
  NeurIPS 2024 Datasets and Benchmarks.
- dmitriigluzdov: PubChem popularity prior (`casmi26-pubchem-popularity-prior`).
- Data: COCONUT (CC BY 4.0), ChEBI, LIPID MAPS, PubChem; competition train.parquet; official metric RDKit 2026.03.3 wheel.
- kratosyan (this team): __MODEL__ learning-to-rank list (our code and weights: casmi-code, casmi-artifacts,
  casmi-static__KERNEL__).
"""
ATTRIBUTION_PC_AT = "- dmitriigluzdov: PubChem popularity prior (`casmi26-pubchem-popularity-prior`).\n"
ATTRIBUTION_PC = """- dmitriigluzdov: PubChem popularity prior (`casmi26-pubchem-popularity-prior`); in this build also the copy of
  ahmedberatozer's PubChem structure store inside it (`casmi26-pubchem-tier/`).
- PubChem-only channel (this build): our FPNet `fpnet_f0..f3` (casmi-artifacts, trained with our own code); the list
  algorithm is rewritten after the runner of canqiang's E006 (pc_runner / probe core with the V17 popularity patch,
  Apache-2.0; the probe core is by ahmedberatozer, MIT).
"""
ATTRIBUTION_PC_E1 = """- dmitriigluzdov: PubChem popularity prior (`casmi26-pubchem-popularity-prior`).
- PubChem-only channel (this build): E006's channel unchanged (pc_runner and probe core by ahmedberatozer, MIT; the V17
  popularity patch and the cell from canqiang's E006, Apache-2.0) on our FPNet pair of the same architecture: fpnet_0 =
  S0 and fpnet_1 = S1 from the outputs of our training notebooks
  __KERNELS__ (our training loop, train.parquet only);
  the casmi modules fpnet / chem / spectra are our MIT port of ahmedberatozer's code (`casmi-e1fpnet-code`).
"""

# ---- --bench (BM2, docs/benchmark-plan.md; контракты K1–K3): прогон на бенчмарке из структур train --------------------
# Вход — выход CPU-кернела <owner>/casmi-bench (scripts/prepare_kaggle_bench.py, K1). Машинерия PSEUDO (COMP →
# /kaggle/working/pseudo_comp, PSEUDO_PRE, PSEUDO_ENG_FILL, дамп K3), но train.parquet — отфильтрованная копия (поток
# row group'ов pyarrow в /tmp, не в выход кернела), а маски пулов bench_mask.json — в каждом движке: в ядре — BENCH_MASK
# (Engine 1), подпроцессам — файл CASMI_BENCH_MASK (Engine 2, OURS, PubChem-канал E006). Правки встроенного кода — по
# якорям (patch_literal / _subst: ровно одно вхождение), сами движки не переписываются. Маска v2 (необязательна,
# расширение K1) — молекулы класса 2 без копии в COCONUT: в продакшне структуры вне train и COCONUT в пуле v2 нет, а тут у
# неё осталась строка train-части статичного пула — она снимается только из производных пула v2 (окна Engine 1,
# best_pool_fz и pool_keys PubChem-канала — как c2b); Engine 2 и OURS (bio, литслой) находят её законно.
BENCH_FILES = ("bench_test.parquet", "bench_sample_submission.csv", "bench_drop.json", "bench_mask.json", "bench_info.json")
BENCH_MASK_ENV = "CASMI_BENCH_MASK"
BENCH_TRAIN = "/tmp/casmi_bench/train.parquet"             # копия train без структур бенчмарка (удаляется в конце)
BENCH_REF_MOLS = 400                                       # молекул скрытого теста (CLAUDE.md): мера бюджетов ICE / GL
BENCH_MIN_LISTS = 0.9                                      # доля молекул со списком движка (псевдотест: 95–99 %)
BENCH_ICE_AT = "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True\n"   # бюджет ICE — в ячейке настройки до COMP
BENCH_COMP_MARK = "# BENCH (kratosyan): бенчмарк из структур train"
BENCH_COMP_NEW = PSEUDO_COMP_OLD + r"""# BENCH (kratosyan): бенчмарк из структур train вместо test.parquet (выход CPU-кернела BENCH_KERNEL —
# scripts/prepare_kaggle_bench.py; формат — K1 в docs/benchmark-plan.md): bench_test.parquet и bench_sample_submission.csv
# — в pseudo_comp, как у PSEUDO; train.parquet — отфильтрованная копия без строк структур бенчмарка (bench_drop.json;
# копия в /tmp — не в выход кернела, последняя ячейка её удаляет); маски пулов bench_mask.json (c2b — вне всех пулов,
# кроме PubChem; c3 — вне всех; v2, если есть, — вне производных пула v2) — движкам: BENCH_MASK здесь (Engine 1), файл
# CASMI_BENCH_MASK — подпроцессам (Engine 2, OURS, PubChem-канал). Бюджеты ICE / GLACIER — по размеру бенчмарка (доля
# покрытых молекул как у скрытого теста из BENCH_REF_MOLS: ICE идёт по lib_max до конца бюджета). Ответы
# bench_answers.csv ноутбук не читает. assert вне try: нет выхода кернела или файла, в нём имена, которые find() ищет по
# всем датасетам, в копии train осталась строка бенчмарка, удаление разошлось со счётчиками кернела бенчмарка.
import shutil
import pyarrow.parquet as _bpq
BENCH_KERNEL, BENCH_FILES, BENCH_FIND_NAMES = __KERNEL__, __FILES__, __FIND_NAMES__
BENCH_TRAIN, BENCH_MASK_JSON = __TRAIN__, '/kaggle/working/bench_mask.json'
BENCH_REF_MOLS, BENCH_MIN_LISTS = __REF_MOLS__, __MIN_LISTS__
def _bench_input(ref):
    '''Каталог выхода кернела ref ('<owner>/<slug>') в /kaggle/input (обе раскладки путей Kaggle): с владельцем в пути —
    ровно один; без него — только если каталог со слагом один (иначе не ясно, чей). Нет или неоднозначно — assert.'''
    _o, _s = ref.split('/')
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=_s)) if os.path.isdir(h)}, key=len)
    assert _h, ('BENCH: не подключён', ref)
    _own = [h for h in _h if h.rstrip('/').endswith('/' + _o + '/' + _s)]
    assert len(_own) == 1 or (not _own and len(_h) == 1), ('BENCH: выход кернела неоднозначен', ref, _h)
    return (_own or _h)[0]
def _bench_filter_train(src, dst, drop):
    '''Копия train.parquet без строк бенчмарка (K1): строка уходит, если её inchikey14 в drop['all'] или пара
    (ingest_lib, inchikey14) в drop['by_lib']. Поток по row group'ам pyarrow: группа источника — одна группа копии
    (читатели train идут по группам), в памяти — одна группа; колонки-словари (pandas category) сверяются по значениям.
    → счётчики; assert по копии, перечитанной с диска: в ней нет ни одного inchikey14 из drop['all'] и ни одной пары из
    by_lib, строк — сколько оставлено, строки сходятся.'''
    import pyarrow as _pa, pyarrow.compute as _pc, pyarrow.parquet as _pq
    def _plain(col):
        return col.cast(col.type.value_type) if _pa.types.is_dictionary(col.type) else col
    def _isin(col, values):
        return _pc.fill_null(_pc.is_in(col, value_set=_pa.array(sorted(set(values)), col.type)), False)
    def _hits(t):
        ik, lib = _plain(t.column('inchikey14')), _plain(t.column('ingest_lib'))
        m_all, m_lib = _isin(ik, drop['all']), None
        for _l, _v in sorted((drop.get('by_lib') or {}).items()):
            _x = _pc.and_(_pc.fill_null(_pc.equal(lib, _l), False), _isin(ik, _v))
            m_lib = _x if m_lib is None else _pc.or_(m_lib, _x)
        return m_all, m_lib
    def _n(m):
        return 0 if m is None else int(_pc.sum(m).as_py() or 0)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pf = _pq.ParquetFile(src)
    st = dict(row_groups=pf.num_row_groups, rows=0, kept=0, removed=0, removed_all=0, removed_by_lib_only=0, written=0,
              left=0)
    with _pq.ParquetWriter(dst, pf.schema_arrow, compression='zstd') as w:
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            m_all, m_lib = _hits(t)
            m = m_all if m_lib is None else _pc.or_(m_all, m_lib)
            t2 = t.filter(_pc.invert(m))
            st['rows'] += t.num_rows
            st['kept'] += t2.num_rows
            st['removed'] += _n(m)
            st['removed_all'] += _n(m_all)
            if t2.num_rows:
                w.write_table(t2, row_group_size=t2.num_rows)
    st['removed_by_lib_only'] = st['removed'] - st['removed_all']
    out = _pq.ParquetFile(dst)                    # копия с диска (две колонки): то, что прочтут движки
    st['written'] = out.metadata.num_rows
    st['left'] = sum(_n(_m) for i in range(out.num_row_groups)
                     for _m in _hits(out.read_row_group(i, columns=['inchikey14', 'ingest_lib'])))
    assert st['left'] == 0 and st['written'] == st['kept'] and st['kept'] + st['removed'] == st['rows'], \
        ('BENCH: в копии train остались строки бенчмарка', st)
    return st
def bench_health(name, lists, report=None, need=(), zero=()):
    '''Движок name отработал на бенчмарке: список (значение lists[mid]) непуст у доли ≥ BENCH_MIN_LISTS молекул
    бенчмарка, отчёт раннера о маске report (файл <выход>_bench.json) прочитан, поля need в нём есть, поля zero — нули.
    Ячейки движков глотают сбой подпроцесса (ENGINE / OURS / PUBCHEM CHANNEL FAILED → пустые списки), а дамп без движка —
    не та конфигурация, что уходит в сабмит: assert сразу после движка. Сводка — BENCH_INFO['health'][name].'''
    _r = None
    if report is not None:
        try:
            _r = json.load(open(report))
        except Exception as _e:
            _r = dict(error=repr(_e))
    _n = sum(bool(lists.get(_m)) for _m in BENCH_MOLS)
    _h = BENCH_INFO.setdefault('health', {})[name] = dict(lists=_n, molecules=len(BENCH_MOLS), report=_r)
    print('BENCH: health', name, json.dumps(_h, default=str), flush=True)
    assert (_n >= BENCH_MIN_LISTS * len(BENCH_MOLS) and all((_r or {}).get(_f) is not None for _f in need)
            and all((_r or {}).get(_f) == 0 for _f in zero)), ('BENCH: движок не отработал на бенчмарке', name, _h)
    return _h
_bd = _bench_input(BENCH_KERNEL)
_bf = {}
for _f in BENCH_FILES:
    _h = glob.glob(os.path.join(_bd, '**', _f), recursive=True)
    assert len(_h) == 1 and os.path.isfile(_h[0]), ('BENCH: файл', _f, _bd, _h)
    _bf[_f] = _h[0]
_clash = sorted(os.path.relpath(p, _bd) for p in glob.glob(os.path.join(_bd, '**', '*'), recursive=True)
                if os.path.basename(p) in BENCH_FIND_NAMES)
assert not _clash, ('BENCH: в выходе бенчмарка имена, которые find() ищет по всем датасетам', _clash)
_drop, _mask = json.load(open(_bf['bench_drop.json'])), json.load(open(_bf['bench_mask.json']))
assert {'all', 'by_lib'} <= set(_drop) and {'c2b', 'c3'} <= set(_mask), ('BENCH: формат drop / mask', sorted(_drop),
                                                                          sorted(_mask))
BENCH_MASK = {_k: {str(_x) for _x in _mask.get(_k) or ()} for _k in ('c2b', 'c3', 'v2')}
BENCH_MOLS = sorted({str(_m) for _m in _bpq.read_table(_bf['bench_test.parquet'],
                                                     columns=['molecule_id']).column(0).to_pylist()})
BENCH_INFO = dict(kernel=BENCH_KERNEL, dir=_bd, sha256={_f: sha256(_p) for _f, _p in _bf.items()},
                  drop=dict(all=len(_drop['all']), by_lib={_k: len(_v) for _k, _v in _drop['by_lib'].items()}),
                  mask={_k: len(_v) for _k, _v in BENCH_MASK.items()}, info=json.load(open(_bf['bench_info.json'])))
_t0 = time.time()
BENCH_INFO['train'] = dict(_bench_filter_train(os.path.join(COMP, 'train.parquet'), BENCH_TRAIN, _drop),
                           secs=round(time.time() - _t0))
# удаление по ключу метрики проверил кернел бенчмарка (check_drop: ни одной строки структур 2/2b/3 по structures.parquet)
# на том же train.parquet; здесь — то же удаление: счётчики строк совпадают (assert выше сверяет копию с drop, а не drop
# с ключами метрики)
_ref = BENCH_INFO['info'].get('drop') or {}
_got = tuple(BENCH_INFO['train'][_k] for _k in ('rows', 'removed', 'removed_by_lib_only'))
assert _got == tuple(_ref.get(_k) for _k in ('rows', 'removed', 'removed_by_lib')), \
    ('BENCH: удаление строк train разошлось с кернелом бенчмарка (bench_info.json: drop)', _got, _ref)
BENCH_BUDGET_SCALE = len(BENCH_MOLS) / BENCH_REF_MOLS     # ICE и GLACIER покрывают ту же долю молекул, что в продакшне
ICE_BUDGET = round(ICE_BUDGET * BENCH_BUDGET_SCALE)
BENCH_INFO['budget'] = dict(molecules=len(BENCH_MOLS), ref_molecules=BENCH_REF_MOLS, scale=BENCH_BUDGET_SCALE,
                            ice=ICE_BUDGET)
_pd = '/kaggle/working/pseudo_comp'; os.makedirs(_pd, exist_ok=True)
if os.path.lexists(os.path.join(_pd, 'train.parquet')):
    os.remove(os.path.join(_pd, 'train.parquet'))
os.symlink(BENCH_TRAIN, os.path.join(_pd, 'train.parquet'))
shutil.copy(_bf['bench_test.parquet'], os.path.join(_pd, 'test.parquet'))
shutil.copy(_bf['bench_sample_submission.csv'], os.path.join(_pd, 'sample_submission.csv'))
with open(BENCH_MASK_JSON, 'w') as _f:
    json.dump({_k: sorted(_v) for _k, _v in BENCH_MASK.items()}, _f)
os.environ['CASMI_BENCH_MASK'] = BENCH_MASK_JSON
COMP = _pd
print('BENCH: COMP ->', COMP, '| train', json.dumps(BENCH_INFO['train']), '| mask', BENCH_INFO['mask'], '| budget',
      json.dumps(BENCH_INFO['budget']), flush=True)
"""
# Engine 1 (ячейка движка, в ядре): окна пула v2 без строк масок — как DropPool симуляции casmi.e1.sim
BENCH_E1_AT = "L = Library('work'); P = Pool('work')\n"
BENCH_E1_POOL = BENCH_E1_AT + r"""# BENCH (kratosyan): маски бенчмарка c2b ∪ c3 ∪ v2 (BENCH_MASK ячейки настройки) — строки пула v2 с этими ключами
# выпадают из окон Engine (Engine.run, candidates и generate берут окна только через pool.window — как DropPool
# casmi.e1.sim); сами строки не удаляются (POOL_POP выровнен по строкам пула); пустое после маски окно ±10 ppm даёт
# запасное ±30 ppm
class _BenchPool:
    def __init__(self, pool, drop):
        self._pool = pool
        self.drop = np.unique(np.asarray(drop, np.int64))
    def window(self, target, ppm):
        w = self._pool.window(target, ppm)
        return w[~np.isin(w, self.drop)] if len(self.drop) else w
    def __getattr__(self, name):
        return getattr(self._pool, name)
_bm = BENCH_MASK['c2b'] | BENCH_MASK['c3'] | BENCH_MASK['v2']
BENCH_E1_DROP = np.array([_i for _i, _k in enumerate(P.key) if _k in _bm], np.int64)
P = _BenchPool(P, BENCH_E1_DROP)
BENCH_INFO['e1_pool_rows_masked'] = int(len(BENCH_E1_DROP))
BENCH_E1_GEN = {}                                     # ключи сгенерированных кандидатов BASE по молекулам (ячейка BASE)
print('BENCH: E1 pool rows masked (c2b + c3 + v2)', len(BENCH_E1_DROP), flush=True)
"""
# ячейка BASE (E1-lite): ключи сгенерированных кандидатов (pid < 0) — до перестановки POOLPOP, для ячейки контроля
BENCH_E1_BASE_AT = "    if POOLPOP_MU > 0 and len(scs) > 1:"
BENCH_E1_BASE = [(BENCH_E1_BASE_AT, "    BENCH_E1_GEN[str(mid)] = sorted({k for k, p in zip(keys, pids_) if p < 0})   "
                                    "# BENCH (kratosyan): сгенерированные\n" + BENCH_E1_BASE_AT)]
# Engine 2 (casmi_engine.py литерала ENG_FILES): пул COCONUT ∪ BIO ∪ train без структур масок
BENCH_E2_POOL = [("    good = np.isfinite(mass)\n", """\
    # BENCH (kratosyan): структуры масок бенчмарка c2b ∪ c3 (файл CASMI_BENCH_MASK) — вне пула Engine 2 (COCONUT, BIO;
    # train уже без них); сверка — по ключам пула (InChIKey14 COCONUT / BIO, inchikey14 train)
    _bench = np.zeros(len(keys), bool)
    if os.environ.get("CASMI_BENCH_MASK"):
        import json as _json
        _bm = _json.load(open(os.environ["CASMI_BENCH_MASK"]))
        _bench = pd.Series(keys, dtype=object).isin(set(_bm["c2b"]) | set(_bm["c3"])).to_numpy()
    globals()["BENCH_POOL_MASKED"] = int(_bench.sum())
    log(f"BENCH: masked pool structures {int(_bench.sum()):,}")
    good = np.isfinite(mass) & ~_bench
""")]
# eng_runner.py: структура масок под ключом другой записи пула — и с выхода (страховка; счётчик — <out>_bench.json)
BENCH_E2_RUNNER = [
    ("    E.find = _find\n", """\
    E.find = _find
    # BENCH (kratosyan): ключи масок бенчмарка c2b ∪ c3 (файл CASMI_BENCH_MASK): пул Engine 2 — без них (build_pool), а
    # структура под ключом другой записи пула снимается и с выхода; счётчики — в <out>_bench.json (ячейка BENCH ноутбука)
    BENCH_KEYS, BENCH_DROPPED = set(), 0
    if os.environ.get('CASMI_BENCH_MASK'):
        _bm = json.load(open(os.environ['CASMI_BENCH_MASK']))
        BENCH_KEYS = set(_bm['c2b']) | set(_bm['c3'])
"""),
    ("            if k is None or k in seen:\n", """\
            if k is not None and k in BENCH_KEYS:   # BENCH (kratosyan)
                BENCH_DROPPED += 1
                continue
            if k is None or k in seen:
"""),
    ("    json.dump(res, open(out, 'w'))\n", """\
    json.dump(res, open(out, 'w'))
    json.dump(dict(pool_masked=getattr(E, 'BENCH_POOL_MASKED', None), dropped=BENCH_DROPPED, mask=len(BENCH_KEYS)),
              open(out.replace('.json', '_bench.json'), 'w'))   # BENCH (kratosyan)
"""),
]
# PubChem-канал E006 (--pc-e1): pc_runner — best_pool_fz без строк масок; V17_PATCH — pool_keys воркеров
BENCH_PC_RUNNER = [
    ("    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')\n", """\
    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')
    # BENCH (kratosyan): строки пула v2 с ключами масок бенчмарка c2b ∪ c3 ∪ v2 (файл CASMI_BENCH_MASK) — не в
    # best_pool_fz (у Engine 1 их в окнах нет); окно ±10 ppm из одних таких строк — как пустое (запасное ±30 ppm)
    BENCH_ROWS = np.zeros(len(pmass), bool)
    if os.environ.get('CASMI_BENCH_MASK'):
        _bm = json.load(open(os.environ['CASMI_BENCH_MASK']))
        BENCH_ROWS = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.isin(
            set(_bm['c2b']) | set(_bm['c3']) | set(_bm.get('v2') or ())).to_numpy()
    print('BENCH: pool rows masked for best_pool_fz', int(BENCH_ROWS.sum()), flush=True)
"""),
    ("        if b <= a:\n", "        if b <= a or BENCH_ROWS[a:b].all():   # BENCH (kratosyan): окно из одних строк масок\n"),
    ("        if b > a:\n            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)",
     "        if b > a and not BENCH_ROWS[a:b].all():   # BENCH (kratosyan): без строк масок\n"
     "            F = np.unpackbits(np.asarray(pfp[a:b])[~BENCH_ROWS[a:b]], axis=1)"),
    ("    json.dump(res, open(OUT, 'w'))\n", """\
    json.dump(res, open(OUT, 'w'))
    json.dump(dict(pool_rows_masked=int(BENCH_ROWS.sum())), open(OUT.replace('.json', '_bench.json'), 'w'))   # BENCH
"""),
]
BENCH_PC_V17 = [("    _init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)\n", """\
    _init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)
    if os.environ.get('CASMI_BENCH_MASK'):   # BENCH (kratosyan): c2b, v2 — не в пуле (кандидат PubChem), c3 — нигде
        import json as _json
        _bm = _json.load(open(os.environ['CASMI_BENCH_MASK']))
        _W['pool_keys'] = (_W['pool_keys'] - set(_bm['c2b']) - set(_bm.get('v2') or ())) | set(_bm['c3'])
""")]
# OURS (литерал OURS_SRC): внешний пул без масок (литслой — только без c3), счётчики пула — <OURS_OUT>_bench.json
BENCH_OURS_AT = "        pool = features.build_pool(cache, None, external, struct_meta)\n"
BENCH_OURS = [(BENCH_OURS_AT, """\
        # BENCH (kratosyan): маски бенчмарка (файл CASMI_BENCH_MASK): c2b ∪ c3 — вне COCONUT (train уже без них), c3 — ещё
        # и вне литслоя PubChem (metric_key 'PC:<ik14>'); сверка по metric_key и inchikey14. structure_meta берёт копию
        # литслоя только у структур вне COCONUT — у c2b из COCONUT она возвращается (c2b остаётся в PubChem-слое).
        # Счётчики — в <OURS_OUT>_bench.json (контроль ячейки BENCH ноутбука: утечка в пуле — assert там)
        _bm = json.load(open(os.environ['CASMI_BENCH_MASK'])) if os.environ.get('CASMI_BENCH_MASK') else None
        if _bm is not None:
            _bc2, _bc3 = set(_bm['c2b']), set(_bm['c3'])
            def _bench_hit(keys, ik14, sets):
                '''Записи масок: литслой ('PC:…') — по sets[1], прочие — по sets[0] (ключ метрики или inchikey14).'''
                keys, ik14 = pd.Series(list(keys), dtype=object), pd.Series(list(ik14), dtype=object)
                lit = keys.astype(str).str.startswith('PC:').to_numpy()
                return np.where(lit, (keys.isin(sets[1]) | ik14.isin(sets[1])).to_numpy(),
                                (keys.isin(sets[0]) | ik14.isin(sets[0])).to_numpy())
            _bsets, _bext = (_bc2 | _bc3, _bc3), 0
            if external is not None:
                _hit = _bench_hit(external['metric_key'], external['inchikey14'] if 'inchikey14' in external.columns
                                  else [None] * len(external), _bsets)
                _bext, external = int(_hit.sum()), external[~_hit]
            if lit is not None and external is not None and 'in_coconut' in lit.columns:
                _cols = ['metric_key', 'inchikey14', 'smiles', 'formula', 'mass']
                external = pd.concat([external, lit.loc[(lit['in_coconut'] == 1) & lit['inchikey14'].isin(_bc2), _cols]],
                                     ignore_index=True)
""" + BENCH_OURS_AT + """\
        if _bm is not None:
            _bleak = _bench_hit(pool.keys, pool.ik14, _bsets)
            _blit = _bench_hit(pool.keys, pool.ik14, (_bc2, _bc2)) & pd.Series(list(pool.keys)).astype(str).str.startswith(
                'PC:').to_numpy()
            json.dump(dict(external_masked=_bext, pool=int(len(pool.keys)), leaks=int(_bleak.sum()), lit_c2b=int(_blit.sum())),
                      open(os.environ['OURS_OUT'].replace('.json', '_bench.json'), 'w'))
            print('BENCH: OURS external masked', _bext, '| pool', len(pool.keys), '| leaks', int(_bleak.sum()),
                  '| c2b in the PubChem literature layer', int(_blit.sum()), flush=True)
""")]
# ячейка контроля — сразу после ячейки BASE (все списки уже есть: Engine 2, OURS, PubChem, BASE; до ICE)
BENCH_CHECK_AT = "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}\n"
BENCH_CHECK_MARK = "# BENCH (kratosyan): контроль масок"
BENCH_CHECK_CELL = r"""# BENCH (kratosyan): контроль масок бенчмарка, когда все списки уже есть (Engine 2, OURS, PubChem, BASE): кандидаты с
# ключом из масок — у каждого движка своим ключом (Engine 2 и PubChem — канонический таутомер, Engine 1 — ключ строки пула
# v2, OURS — ключ метрики и inchikey14 пула внутри раннера; точная сверка по ключу метрики — офлайн, по дампу). Engine 2 и
# OURS — c2b ∪ c3, пул Engine 1 — c2b ∪ c3 ∪ v2; PubChem — только c3 (c2b и v2 там и должны быть). Сгенерированные
# Engine 1 (BENCH_E1_GEN ячейки BASE: pid < 0) и снятые раннером Engine 2 с выхода (ключ другой записи пула) — только
# печать. Каждый движок обязан отчитаться о маске (Engine 1 — BENCH_INFO, подпроцессы — файл <выход>_bench.json), и пустой
# список его не освобождает: сбой подпроцесса ячейка движка глотает. BASE — список у доли ≥ BENCH_MIN_LISTS молекул.
# Снимок для дампа (BASE_TAIL_KEYS, BASE_GEN): ключи хвоста BASE и сгенерированные — ячейка ICE обрежет BASE до 25 и
# потеряет метку '|gen', а офлайн-сверке масок по ключу метрики они нужны. assert вне try: утечка маски портит бенчмарк,
# а падение здесь дешевле полного прогона.
def _bench_side(path):
    try:
        return json.load(open(path))
    except Exception as _e:
        return dict(error=repr(_e))
_bm, _b3 = BENCH_MASK['c2b'] | BENCH_MASK['c3'], BENCH_MASK['c3']
_b1 = _bm | BENCH_MASK['v2']
_gen = globals().get('BENCH_E1_GEN')
_bgen = [(_k in _b1, _k in set(_gen.get(str(_m)) or ()) if _gen is not None else str(_f).endswith('|gen'))
         for _m, _v in BASE.items() for _k, _f in zip(_v[1], _v[4])]
BASE_TAIL_KEYS = {str(_m): list(_v[1]) for _m, _v in BASE.items()}
BASE_GEN = {str(_m): sorted(set(_gen.get(str(_m)) or ())) if _gen is not None else
            sorted({_k for _k, _f in zip(_v[1], _v[4]) if str(_f).endswith('|gen')}) for _m, _v in BASE.items()}
_lk = dict(engine2=sum(_k in _bm for _v in ENG.values() for _k in (_v.get('keys') or [])),
           pubchem=sum(_k in _b3 for _v in PC.values() for _k in (_v.get('pc_keys') or [])),
           engine1=sum(_m and not _g for _m, _g in _bgen))
_info = dict(engine2_runner=_bench_side('/kaggle/working/eng_lists_bench.json'),
             ours_runner=_bench_side('/kaggle/working/ours_lists_bench.json'),
             pubchem_runner=_bench_side('/kaggle/working/pc_lists_bench.json'),
             pubchem_c2b=sum(_k in BENCH_MASK['c2b'] for _v in PC.values() for _k in (_v.get('pc_keys') or [])),
             pubchem_v2=sum(_k in BENCH_MASK['v2'] for _v in PC.values() for _k in (_v.get('pc_keys') or [])),
             engine1_generated=sum(_m and _g for _m, _g in _bgen), engine1_errors=globals().get('n_err'))
_lk['ours'] = _info['ours_runner'].get('leaks') if 'OURS_SRC' in globals() else 0
_rep = dict(engine2=_info['engine2_runner'].get('pool_masked') is not None,
            pubchem=globals().get('PC_E1_INFO') is None or 'pool_rows_masked' in _info['pubchem_runner'],
            engine1=globals().get('E1_OWN_INFO') is None or ('e1_pool_rows_masked' in BENCH_INFO and _gen is not None))
BENCH_INFO.update(leaks=_lk, check=_info)
print('BENCH: candidates with a masked key per engine', json.dumps(_lk), '|', json.dumps(_info, default=str), flush=True)
assert _lk == dict(engine2=0, pubchem=0, engine1=0, ours=0) and all(_rep.values()), \
    ('BENCH: кандидаты с маскированным ключом или подпроцесс без маски', _lk, _rep, _info)
bench_health('base', {str(_m): _v[0] for _m, _v in BASE.items()})
"""
# сразу после ячейки движка (Engine 2 — после PSEUDO_ENG_FILL): движок отработал — сбой подпроцесса ячейка глотает, а
# падение сразу дешевле, чем после Engine 1 (~1.5 ч прогона); движок → (метка ячейки движка, вызов bench_health)
BENCH_HEALTH_MARK = "# BENCH-HEALTH (kratosyan)"
BENCH_HEALTH = {
    "engine2": ("ENG_FILES = {", "bench_health('engine2', {_m: _v.get('smiles') for _m, _v in ENG.items()}, "
                                 "'/kaggle/working/eng_lists_bench.json', need=('pool_masked',))"),
    "ours": ("OURS_SRC = ", "bench_health('ours', OURS, '/kaggle/working/ours_lists_bench.json', need=('leaks',), "
                            "zero=('leaks',))"),
    "pubchem": (PC_RUN_OLD, "bench_health('pubchem', PC, '/kaggle/working/pc_lists_bench.json', "
                            "need=('pool_rows_masked',))"),
}
BENCH_HEALTH_CELL = (BENCH_HEALTH_MARK + ": {name} отработал на бенчмарке (списки у доли ≥ BENCH_MIN_LISTS молекул, "
                     "отчёт раннера о маске) — ячейка выше\n# глотает сбой подпроцесса, а дамп без движка — не та "
                     "конфигурация, что уходит в сабмит\n{call}\n")
# ячейка ICEBERG + GLACIER: бюджет GLACIER — по размеру бенчмарка (ICE — в ячейке настройки), в BENCH_INFO
BENCH_GL_AT = ("GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, "
               "changed_vs_ice_top1=0), 1.0, 4000\n")
BENCH_GL = [(BENCH_GL_AT, BENCH_GL_AT + "GL_BUDGET = round(GL_BUDGET * BENCH_BUDGET_SCALE)   # BENCH (kratosyan): доля "
                                        "покрытых — как на скрытом тесте\nBENCH_INFO['budget']['gl'] = GL_BUDGET\n")]
# последней ячейкой (после итогового дампа): отфильтрованная копия train больше не нужна
BENCH_CLEANUP = r"""# BENCH (kratosyan): отфильтрованная копия train (в /tmp, не в выходе кернела) больше не нужна — ссылка и файл удаляются
_bt = os.path.join(COMP, 'train.parquet')
if os.path.islink(_bt) and os.path.realpath(_bt) == os.path.realpath(BENCH_TRAIN):
    os.remove(_bt)
    os.remove(BENCH_TRAIN)
print('BENCH: filtered train copy removed', not os.path.exists(BENCH_TRAIN), flush=True)
"""
BENCH_NOTE = ("BENCH run on {ref} (train structures as a test-like benchmark, scripts/prepare_kaggle_bench.py: train.parquet "
              "filtered of their rows, candidate-pool masks c2b / c3 in every engine, ICEBERG / GLACIER budgets scaled to "
              "its size) with a dump for offline evaluation")

# ---- --holdout-models (BM2): банк Engine 1 и PubChem-канал на одной H (S0 и S1 видели весь train, H — без фолда 0 и
# наших сплитов: research-provenance.md) — для бенчмарка из структур сплитов
HOLDOUT_FILE = E1_BANK_FILES["H"]                       # H/holdout_H.pt выхода первого кернела --e1-own / --pc-e1
HOLDOUT_E1_ENGINE = [
    ("FP bank\n= our S0 only (no fallback)", "FP bank\n= our H only (no fallback)"),
    ("assert (os.path.basename(_s0) == 'fpnet_S0.pt' and", "assert (os.path.basename(_s0) == 'holdout_H.pt' and"),
    ("('E1-OWN: банк FPNet не наш S0', _s0)", "('E1-OWN: банк FPNet не наш H', _s0)"),
    ("# ровно наш S0: запасного пути нет", "# ровно наш H (--holdout-models): запасного пути нет"),
    ("('E1-OWN: банк S0 не под пул'", "('E1-OWN: банк H не под пул'"),
    ("print('engine FP bank: our S0', _s0, flush=True)", "print('engine FP bank: our holdout H', _s0, flush=True)"),
]
HOLDOUT_E1_DOC = (E1_BANK_DOC_OLD + " and its ranker is our LightGBM E1-lite (`casmi-e1rank`, trained on our simulation "
                  "of this\nengine). ",
                  "Its FPNet bank is our holdout model\nH (`casmi-e1fpnet-hs0`, our training loop on `train.parquet` without "
                  "fold 0 and our validation splits; --holdout-models)\nand its ranker is our LightGBM E1-lite "
                  "(`casmi-e1rank`, trained on our simulation of this engine).\n")
HOLDOUT_E1_BASE_DOC = ("our FPNet S0", "our holdout FPNet H")
HOLDOUT_E1_ATTR = ("with our holdout FPNet H\n  (`__S0__`, our training loop on train.parquet without fold 0 and our "
                   "validation splits)\n  as its FP bank")
HOLDOUT_E1_CREDITS = "on our holdout FPNet H and our ranker"
HOLDOUT_PC_SHA_OLD = ("assert len({m['sha256'] for m in PC_E1_INFO['models'].values()}) == 2, ('PC-E1: fpnet_0 и fpnet_1 — "
                      "один файл', PC_E1_INFO)\n")
HOLDOUT_PC_SHA_NEW = ("# HOLDOUT (kratosyan, --holdout-models): оба слота — одна модель H (раннер ждёт ровно два fpnet_*.pt: "
                      "среднее двух\n# копий есть H); S0 и S1 видели весь train — на бенчмарке из его структур их нет\n"
                      "assert len({m['sha256'] for m in PC_E1_INFO['models'].values()}) == 1 and all(\n"
                      "    m['file'] == " + repr(HOLDOUT_FILE) + " for m in PC_E1_INFO['models'].values()), "
                      "('PC-E1: слоты — не одна H', PC_E1_INFO)\n")
HOLDOUT_PC_DOC = ("'''PubChem-only channel in its own process -- E006 code, unchanged; PC-E1 (kratosyan): V3CODE / V3MOD = "
                  "our MIT port of the casmi modules and our holdout FPNet H in both slots (previous cell)'''\n")
HOLDOUT_PC_ATTR = ("on our FPNet pair of the same architecture: fpnet_0 =\n  S0 and fpnet_1 = S1 from the outputs of our "
                   "training notebooks\n",
                   "on our holdout FPNet H of the same architecture in\n  both slots (fpnet_0 = fpnet_1 = H, without fold 0 "
                   "and our validation splits) from the output of our training notebook\n")

# ---- --e2-nofp-ours (BM2): nofp-ранкер Engine 2 (--e2-nofp) на НАШИХ строках вместо строк megayak ---------------------
# Строки megayak (sim_rank_rows_nofp.npz) содержат все 250 структур npx как запросы (README датасета) — утечка на npx;
# наши (casmi-e2rows-long, src/casmi/e2rows.py) — запросы вне наших сплитов, формат тот же (casmi.e2rows.merge).
E2NOFP_OURS_KERNEL = "casmi-e2rows-long"                   # по умолчанию: выход кернела строк
E2NOFP_OURS_ROWS = E2OWN_ROWS[1][1:]                       # (файл, ширина X, массивы npz, блоки) — как у E2-OWN-FP
E2NOFP_OURS_ENV = "CASMI_E2_NOFP_OURS"
E2NOFP_OURS_DROPPED = E2OWN_MEGAYAK.split("/")[1]
E2NOFP_OURS_MARK = "# E2-NOFP-OURS (kratosyan): nofp-ранкер Engine 2"
E2NOFP_OURS_CELL = r"""# E2-NOFP-OURS (kratosyan): nofp-ранкер Engine 2 (--e2-nofp: без FPNet и pv-ранкера) обучается на НАШИХ строках
# sim_rank_rows_nofp_ours.npz (выход кернела строк: наша симуляция запросов поверх движка E006, src/casmi/e2rows.py;
# запросы — вне наших сплитов) вместо строк megayak (в их запросах — все 250 структур npx, README датасета; датасет не
# подключён — assert ниже). Файл — ровно один в выходе кернела, формат — по заголовкам npz (массивы, ширина X, блоки);
# путь — в CASMI_E2_NOFP_OURS: раннер Engine 2 берёт его оттуда, а не через find(). assert вне try: на скрытом прогоне
# входы те же, что на коммите; в run_manifest.json — E2_NOFP_OURS_INFO (sha256, форма).
import zipfile
import numpy as np
E2_NOFP_OURS_KERNEL, E2_NOFP_OURS_ROWS, E2_NOFP_OURS_DROPPED = __KERNEL__, __ROWS__, __DROPPED__
E2_NOFP_OURS_FIND_NAMES = __FIND_NAMES__
def _e2nofp_input(ref):
    '''Каталог выхода кернела ref ('<owner>/<slug>') в /kaggle/input (обе раскладки путей Kaggle): с владельцем в пути —
    ровно один; без него — только если каталог со слагом один. Нет или неоднозначно — assert.'''
    _o, _s = ref.split('/')
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=_s)) if os.path.isdir(h)}, key=len)
    assert _h, ('E2-NOFP-OURS: не подключён', ref)
    _own = [h for h in _h if h.rstrip('/').endswith('/' + _o + '/' + _s)]
    assert len(_own) == 1 or (not _own and len(_h) == 1), ('E2-NOFP-OURS: выход кернела неоднозначен', ref, _h)
    return (_own or _h)[0]
_w = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
             for h in glob.glob(pat.format(s=E2_NOFP_OURS_DROPPED))})
_w += sorted(glob.glob(os.path.join('/kaggle/input', '**', 'sim_rank_rows_nofp.npz'), recursive=True))
assert not _w, ('E2-NOFP-OURS: подключены строки megayak', _w)
_rd = _e2nofp_input(E2_NOFP_OURS_KERNEL)
_clash = sorted(os.path.relpath(p, _rd) for p in glob.glob(os.path.join(_rd, '**', '*'), recursive=True)
                if os.path.basename(p) in E2_NOFP_OURS_FIND_NAMES or p.endswith('.whl'))
assert not _clash, ('E2-NOFP-OURS: в выходе кернела строк имена, которые find() ищет по всем датасетам', _clash)
_name, _width, _keys, _blocks = E2_NOFP_OURS_ROWS
_hits = glob.glob(os.path.join(_rd, '**', _name), recursive=True)
assert len(_hits) == 1 and os.path.isfile(_hits[0]), ('E2-NOFP-OURS: файл', _name, _rd, _hits)
_sh = {}
with zipfile.ZipFile(_hits[0]) as _zf:                   # формы массивов — по заголовкам .npy, данные не читаются
    for _m in _zf.namelist():
        with _zf.open(_m) as _f:
            _v = np.lib.format.read_magic(_f)
            _hd = (np.lib.format.read_array_header_1_0(_f) if _v == (1, 0)
                   else np.lib.format.read_array_header_2_0(_f))
        _sh[_m[:-len('.npy')] if _m.endswith('.npy') else _m] = tuple(int(_x) for _x in _hd[0])
_n = _sh['X'][0] if len(_sh.get('X', ())) == 2 else 0
assert (sorted(_sh) == sorted(_keys) and _n > 0 and _sh['X'][1] == _width
        and all(_sh[_a] == (_n,) for _a in _keys if _a not in ('X', 'blocks'))), ('E2-NOFP-OURS: формат строк', _name, _sh)
with np.load(_hits[0]) as _z:
    _b = [str(_x) for _x in _z['blocks']]
assert _b == list(_blocks), ('E2-NOFP-OURS: блоки строк', _name, _b)
E2_NOFP_OURS_INFO = dict(kernel=E2_NOFP_OURS_KERNEL, file=_name, path=_hits[0], sha256=sha256(_hits[0]),
                         shape=list(_sh['X']))
os.environ['CASMI_E2_NOFP_OURS'] = _hits[0]
print('E2-NOFP-OURS: nofp ranker rows', _hits[0], E2_NOFP_OURS_INFO['shape'], f'{time.time()-T0:.0f}s', flush=True)
"""
# eng_runner.py: строки nofp-ранкера — путь из ячейки E2-NOFP-OURS; casmi_engine.py: fit_rankers — только на нашем файле
E2NOFP_OURS_RUNNER = [("E.find('sim_rank_rows_nofp.npz'), None, fp_models,",
                       "os.environ['CASMI_E2_NOFP_OURS'], None, fp_models,")]
E2NOFP_OURS_ENGINE = [("def fit_rankers(rank_train_path):\n",
                       E2OWN_ROWS_FN.replace("E2-OWN-FP", "E2-NOFP-OURS") + "def fit_rankers(rank_train_path):\n"),
                      ("    ours, blocks = fit_rankers(our_rank_path)\n",
                       '    ours, blocks = fit_rankers(_ours_rows(our_rank_path, "sim_rank_rows_nofp_ours.npz"))   '
                       '# E2-NOFP-OURS (kratosyan)\n')]
E2NOFP_OURS_DOC = ("- **Ranking** uses one gradient-boosted ranker, trained in the notebook on our simulated rows without "
                   "fingerprint features (`sim_rank_rows_nofp_ours.npz` from `__KERNEL__`); megayak's rows and prvsiyan's "
                   "ranker on `rank_train.npz` are off.\n")
E2NOFP_OURS_MANIFEST_ADD = ("               e2_nofp_ours=E2_NOFP_OURS_INFO,   # E2-NOFP-OURS (kratosyan): наши строки "
                            "nofp-ранкера\n")
E2NOFP_OURS_ATTR = ("- Engine 2 nofp ranker rows (this build): ours, `sim_rank_rows_nofp_ours.npz` from `__KERNEL__` (our "
                    "simulation of\n  this engine on train.parquet after megayak's recipe, queries outside our validation "
                    "splits).\n")


# ---- --e2-nofp-bal [mono|plain] (rowsdiag 2026-10-24): веса классов nofp-ранкера на наших строках ---------------------
# fit_rankers E006: строкам класса 1 (S = 0) вес wA, класса 2 — 1 − wA (RANK.W_A = 0.35 / 0.55). У megayak классы равны
# по числу строк (2250 + 2250 групп) и доля веса класса 1 = wA. Наши строки (casmi-e2rows-ob): класс 1 пишется, только
# если у структуры остались спектры, — 391 группа против 2400, доля веса класса 1 0.059 / 0.125; ранкер учится не
# верить совпадению с библиотекой (LB 0.401 → 0.392). Патч: веса — константы по классам, доля класса 1 = wA, сумма —
# как у E006 (min_samples_leaf / l2 в тех же единицах); на строках с равными классами — веса E006. mono (по
# умолчанию) — ещё монотонность по колонкам сходства с библиотекой (lib, lib_mean, libsh: значение и «− max» ↑,
# ранг ↓; раскладка base|libx|anapol|fragx, 51 колонка — assert) и 500 итераций без ранней остановки.
# Офлайн (rowsdiag wf/fix: megayak без артефакта порядка строк, enveda-np-examples, 500 групп): MRR 0.574 → 0.664
# (plain) / 0.678 (mono); наши строки OOF: 0.883 → 0.874 / 0.878.
E2NOFP_BAL_OLD = ("    rankers = [_hgb(X, Y, np.where(S == 0, wA, 1.0 - wA), sd, RANK.GBM) for wA in RANK.W_A "
                  "for sd in RANK.SEEDS]\n")
E2NOFP_BAL_NEW = '''    # E2-NOFP-BAL (kratosyan): доля веса класса 1 = wA при любом соотношении классов (наши строки: 391 / 2400 групп)
    n0, n1 = int((S == 0).sum()), int((S == 1).sum())
    assert n0 > 0 and n1 > 0, ("E2-NOFP-BAL: нет строк класса", n0, n1)
    gbm = dict(RANK.GBM)
    if __MONO__:   # монотонность по сходству с библиотекой: значение и «− max» ↑, ранг (0 — лучший) ↓; 500 итераций
        blk = [str(b) for b in z["blocks"]]
        assert blk == ["base", "libx", "anapol", "fragx"] and X.shape[1] == 51, ("E2-NOFP-BAL: раскладка", blk, X.shape)
        mono = [0] * X.shape[1]
        for j in (0, 3, 31, 33, 34, 36):     # lib, lib − max, lib_mean, lib_mean − max, libsh, libsh − max
            mono[j] = 1
        for j in (1, 32, 35):                # ранги lib, lib_mean, libsh
            mono[j] = -1
        gbm.update(monotonic_cst=mono, early_stopping=False)

    def wbal(wA):
        e = np.where(S == 0, wA, 1.0 - wA)
        w = np.where(S == 0, wA / n0, (1.0 - wA) / n1)
        return w * (e.sum() / w.sum())
    rankers = [_hgb(X, Y, wbal(wA), sd, gbm) for wA in RANK.W_A for sd in RANK.SEEDS]
    log(f"E2-NOFP-BAL: class-1 rows {n0:,} / class-2 rows {n1:,}; class-1 weight share = W_A {RANK.W_A}; "
        f"mono {__MONO__}; n_iter {[int(m.n_iter_) for m in rankers]}")
'''
E2NOFP_BAL_MODES = ("mono", "plain")


# ---- --e2-banks: банки кандидатов Engine 2 — выход нашего кернела (решение организаторов 22.10, compliance-2026-10-23) ----
# Код Engine 2 не меняется: build_pool берёт coco_* из dirname(find('coco_fp.npy')), bio_* — из dirname(find('bio_fp.npy')),
# eng_runner — fp_bits.npy рядом с coco_fp.npy. Ячейка E2-BANKS (перед Engine 2, после E2-NOFP-OURS) гарантирует, что эти
# find() попадают в выход нашего кернела банков (scripts/prepare_kaggle_banks.py → scripts/build_e2_banks.py) и что строки
# nofp-ранкера посчитаны на тех же банках (e2rows_banks.json кернела строк: banks_key — e2banks_key, BK.BANKS_KEY_SRC,
# тот же текст, что в кернелах pvfp-data-ob и строк; sha256 манифеста — только для сведения).
E2BANKS_KERNEL = "casmi-e2banks"
E2BANKS_DROP = list(EB.THIRD_PARTY)
E2BANKS_DROPPED_DIRS = EB.THIRD_PARTY_DIRS
E2BANKS_FILES = EB.BANK_FILES
E2BANKS_NBITS = 6930                                  # литерал pool_fps движка [:, :6930]
assert EB.NBITS == E2BANKS_NBITS
E2BANKS_OLD_ROWS = ("casmi-e2rows", "casmi-e2rows-lib", "casmi-e2rows-long", "casmi-e2rows-dev")   # на банках prvsiyan /
# sergiomalv (явный отказ); остальные слаги — allowlist e2banks_rows_error: BANKS в run.py локальной папки или слаг *-ob
E2BANKS_ROWS_SUFFIX = "-ob"                           # prepare_kaggle_e2rows.py --prefix casmi-e2rows-ob --banks …
E2BANKS_MARK = "# E2-BANKS (kratosyan): банки кандидатов Engine 2"
E2BANKS_ENGINE_ANCHORS = ('    d = os.path.dirname(find("coco_fp.npy"))\n', BIO_BLOCK_OLD, "axis=1)[:, :6930]")
E2BANKS_RUNNER_ANCHOR = "return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')"
E2BANKS_DOC = ("- **Candidates** come from COCONUT, ChEBI/LIPID MAPS (BIO) and the training structures; in this fork the "
               "COCONUT and BIO banks are ours (`__KERNEL__`: built by our code scripts/build_e2_banks.py, embedded in that "
               "kernel, from the official COCONUT 2026-09, ChEBI release 255 and LIPID MAPS LMSD files).\n")
E2BANKS_ATTR_ENG = ("- Engine 2: prvsiyan (analog propagation, spectral matching, MetFrag-lite; its COCONUT and ChEBI/LIPID "
                    "MAPS candidate\n  pools are replaced by our banks in this build)\n  and megayak")   # хвост = BIO_ATTR_OLD
# атрибуция банков: код сборки не называется публичным — кернел банков приватный, пока его не опубликуют (--public,
# решение пользователя); правило fp_bits — обе ветки select_bits (какая сработала — в манифесте банков и run_manifest)
E2BANKS_ATTR = ("- Engine 2 candidate banks (this build): ours, `__KERNEL__` (our code scripts/build_e2_banks.py, embedded "
                "in that\n  kernel's run.py): COCONUT 2026-09 (CC0), ChEBI release 255 and the LIPID MAPS Structure "
                "Database (CC BY 4.0;\n  snapshot sha256 and date in the bank manifest). COCONUT normalisation (largest "
                "fragment, 5-120 heavy atoms,\n  uncharged, 100-1300 Da, InChIKey14 dedup by np_likeness) after "
                "cubres/enveda-casmi-2026 reproduction/legacy-v2\n  build_coconut.py (Apache-2.0). The 6,930 fingerprint "
                "bits: bits with train-structure frequency in 0.005-0.995\n  (cubres legacy-v2 rule); if that rule does "
                "not give exactly 6,930 bits, the 6,930 bits with the largest min(f, 1-f)\n  (the rule used is recorded "
                "in the bank manifest and in run_manifest.json).\n")
E2BANKS_DATA = ("- Data: COCONUT (CC BY 4.0), ChEBI, LIPID MAPS,", "- Data: COCONUT (CC0), ChEBI (CC BY 4.0), LIPID MAPS (CC BY 4.0),")
E2BANKS_MANIFEST_ADD = "               e2_banks=E2_BANKS_INFO,   # E2-BANKS (kratosyan): наши банки кандидатов Engine 2\n"
E2BANKS_CELL = r"""# E2-BANKS (kratosyan): банки кандидатов Engine 2 — выход нашего кернела (scripts/prepare_kaggle_banks.py →
# scripts/build_e2_banks.py: COCONUT 2026-09 (CC0), ChEBI rel255 и LIPID MAPS LMSD (CC BY 4.0), наш код сборки)
# вместо prvsiyan/coconut-casmi26-candidates и sergiomalv/casmi-chebi-lmsd-structures (кода сборки нет; решение
# организаторов 22.10 о промежуточных данных). Код Engine 2 тот же: build_pool берёт coco_* из dirname(find('coco_fp.npy')),
# bio_* — из dirname(find('bio_fp.npy')), eng_runner — fp_bits.npy рядом с coco_fp.npy; find() — самый короткий путь по
# всем входам. Здесь: сторонних банков нет; каждый файл банков во входах один и он наш (fp_bits.npy есть ещё в v2-pool —
# его eng_runner не берёт); sha256 = манифесту; ширина 6 930 бит (867 байт, литерал pool_fps); строки nofp-ранкера
# (ячейка E2-NOFP-OURS) посчитаны на этих же банках: banks_key справки строк (e2banks_key — sha256 файлов банков и
# nbits, тот же текст в кернелах pvfp-data-ob и строк) = banks_key подключённых банков; изменчивые поля манифеста
# (created_utc, даты / ETag источников) в ключ не входят. assert вне try; в run_manifest.json — E2_BANKS_INFO.
import json
import numpy as np
E2_BANKS_KERNEL, E2_BANKS_DROPPED, E2_BANKS_FILES, E2_BANKS_NBITS = __KERNEL__, __DROPPED__, __FILES__, __NBITS__
E2_BANKS_MANIFEST, E2_BANKS_FIND_NAMES = __MANIFEST__, __FIND_NAMES__
__BANKS_KEY__
def _e2banks_input(ref):
    '''Каталог выхода кернела ref ('<owner>/<slug>') в /kaggle/input (обе раскладки путей Kaggle): с владельцем в пути —
    ровно один; без него — только если каталог со слагом один. Нет или неоднозначно — assert.'''
    _o, _s = ref.split('/')
    _h = sorted({h for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
                 for h in glob.glob(pat.format(s=_s)) if os.path.isdir(h)}, key=len)
    assert _h, ('E2-BANKS: не подключён', ref)
    _own = [h for h in _h if h.rstrip('/').endswith('/' + _o + '/' + _s)]
    assert len(_own) == 1 or (not _own and len(_h) == 1), ('E2-BANKS: выход кернела неоднозначен', ref, _h)
    return (_own or _h)[0]
def _e2banks_head(p):
    '''(форма, fortran_order, dtype.str) .npy по заголовку — данные не читаются.'''
    with open(p, 'rb') as _f:
        _v = np.lib.format.read_magic(_f)
        _hd = (np.lib.format.read_array_header_1_0(_f) if _v == (1, 0) else np.lib.format.read_array_header_2_0(_f))
    return tuple(int(_x) for _x in _hd[0]), bool(_hd[1]), _hd[2].str
_w = sorted({h for _s in E2_BANKS_DROPPED for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}', '/kaggle/input/*/*/{s}')
             for h in glob.glob(pat.format(s=_s)) if os.path.isdir(h)})
assert not _w, ('E2-BANKS: подключены сторонние банки Engine 2', _w)
_bd = _e2banks_input(E2_BANKS_KERNEL)
_bf = {}
for _f in E2_BANKS_FILES + (E2_BANKS_MANIFEST,):
    _all = sorted(glob.glob(os.path.join('/kaggle/input', '**', _f), recursive=True), key=len)
    _own = [p for p in _all if p.startswith(_bd.rstrip('/') + '/')]
    assert len(_own) == 1 and (_all == _own or _f == 'fp_bits.npy'), ('E2-BANKS: файл во входах', _f, _bd, _all)
    _bf[_f] = _own[0]
assert len({os.path.dirname(_p) for _p in _bf.values()}) == 1, ('E2-BANKS: файлы банков не в одном каталоге', _bf)
_clash = sorted(os.path.relpath(p, _bd) for p in glob.glob(os.path.join(_bd, '**', '*'), recursive=True)
                if os.path.basename(p) in E2_BANKS_FIND_NAMES or p.endswith('.whl')
                or (os.path.basename(p).startswith('fp_') and p.endswith('.pt')))
assert not _clash, ('E2-BANKS: в выходе банков имена, которые find() ищет по всем входам', _clash)
with open(_bf[E2_BANKS_MANIFEST]) as _f:
    _man = json.load(_f)
_sha = {_f: sha256(_bf[_f]) for _f in E2_BANKS_FILES}
assert _sha == {_f: ((_man.get('files') or {}).get(_f) or {}).get('sha256') for _f in E2_BANKS_FILES}, \
    ('E2-BANKS: sha256 файлов ≠ манифесту банков', _sha)
_bits = np.load(_bf['fp_bits.npy'])
assert (_bits.dtype == np.int64 and _bits.shape == (E2_BANKS_NBITS,) and bool(np.all(np.diff(_bits) > 0))
        and int(_bits[0]) >= 0 and int(_bits[-1]) < 10407 and _man.get('nbits') == E2_BANKS_NBITS), \
    ('E2-BANKS: fp_bits', _bits.dtype, _bits.shape, _man.get('nbits'))
_n = {}
for _p in ('coco', 'bio'):
    _fs, _ffo, _fdt = _e2banks_head(_bf[_p + '_fp.npy'])
    _ms, _mfo, _mdt = _e2banks_head(_bf[_p + '_mass.npy'])
    assert (len(_fs) == 2 and _fs[0] > 0 and _fs[1] == (E2_BANKS_NBITS + 7) // 8 and _fdt == '|u1' and not _ffo
            and _ms == (_fs[0],) and _mdt == '<f8' and (_man.get(_p) or {}).get('rows') == _fs[0]), \
        ('E2-BANKS: формат банка', _p, _fs, _fdt, _ms, _mdt)
    _n[_p] = _fs[0]
_rd = os.path.dirname(E2_NOFP_OURS_INFO['path'])          # выход кернела строк (ячейка E2-NOFP-OURS)
_rb = glob.glob(os.path.join(_rd, '**', 'e2rows_banks.json'), recursive=True)
_ri = glob.glob(os.path.join(_rd, '**', 'e2rows_inputs.json'), recursive=True)
assert len(_rb) == 1 and len(_ri) == 1, ('E2-BANKS: у строк nofp нет справки о банках', _rd, _rb, _ri)
with open(_rb[0]) as _f:
    _rbj = json.load(_f)
# банки строк = подключённым по banks_key: перезапуск кернела банков с теми же файлами (другой sha256 манифеста) — те же
# банки; другие файлы (иной снимок LMSD и т. п.) — отказ; справка прежнего формата (только sha256 манифеста) — отказ
_bkey = e2banks_key(_man)
_msha = sha256(_bf[E2_BANKS_MANIFEST])                    # для сведения (run_manifest), не сверяется
assert _rbj.get('banks_key'), ('E2-BANKS: справка строк nofp без banks_key — e2rows_banks.json прежней сборки строк '
                               '(сверка по sha256 манифеста); пересоберите строки prepare_kaggle_e2rows.py --banks',
                               _rb[0])
assert _rbj['banks_key'] == _bkey, ('E2-BANKS: строки nofp посчитаны на других банках', _rbj['banks_key'], _bkey)
with open(_ri[0]) as _f:
    _rij = json.load(_f)
_slug = E2_BANKS_KERNEL.split('/')[1]
for _k, _s in sorted(_rij.items()):
    _pl = _s.get('pool') or {}
    assert (_pl.get('nbits') == _pl.get('unpacked') == E2_BANKS_NBITS and _pl.get('n_bio') == _n['bio']
            and _slug in str(_pl.get('bio')).split('/')), ('E2-BANKS: пул строк nofp', _k, _pl)
E2_BANKS_INFO = dict(kernel=E2_BANKS_KERNEL, dir=_bd, banks_key=_bkey, manifest_sha256=_msha, sha256=_sha, rows=_n,
                     nbits=E2_BANKS_NBITS, fp_bits_rule=(_man.get('fp_bits') or {}).get('rule_used'),
                     sources={_k: {_x: (_v or {}).get(_x) for _x in ('release', 'url', 'sha256')}
                              for _k, _v in (_man.get('sources') or {}).items()})
print('E2-BANKS: candidate banks', _bd, _n, 'banks_key', _bkey[:16], 'manifest', _msha[:16], f'{time.time()-T0:.0f}s',
      flush=True)
"""


def replace_cell(nb: dict, marker: str, source: str) -> None:
    """Ячейка кода с marker (ровно одна) целиком заменяется на source."""
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, (marker, len(hit))
    hit[0]["source"] = source.splitlines(keepends=True)


def patch_literal(nb: dict, marker: str, anchor: str, pairs: list[tuple[str, str]]) -> None:
    """Строковый литерал ячейки marker, содержащий anchor (встроенный исходник файла): замены pairs внутри его значения
    (каждая — ровно одно вхождение); литерал переписывается через repr — в ноутбуке уже исправленный исходник."""
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, (marker, len(hit))
    s = "".join(hit[0]["source"])
    lits = [n for n in ast.walk(ast.parse(s))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and anchor in n.value]
    assert len(lits) == 1, (anchor, len(lits))
    seg = ast.get_source_segment(s, lits[0])
    assert s.count(seg) == 1, anchor
    val = lits[0].value
    for old, new in pairs:
        assert val.count(old) == 1, (anchor, old[:60], val.count(old))
        val = val.replace(old, new)
    hit[0]["source"] = s.replace(seg, repr(val)).splitlines(keepends=True)


def drop_dreams_tail(nb: dict) -> None:
    """Финальный проход без хвоста DreaMS: глобальный поиск dreams_np_*.npy по всем датасетам и ветка дозаполнения."""
    patch_cell(nb, DREAMS_GLOB_OLD, [(DREAMS_GLOB_OLD, DREAMS_GLOB_NEW), (DREAMS_BLOCK_OLD, "")])


def clean_allowed(user: str, pc_ours: bool = False, bio_src: str | None = None, e2_own_fp: bool = False,
                  e2_nofp_ours: bool = False, e2_banks: bool = False) -> set[str]:
    """Allowlist датасетов чистой сборки. С явным --bio-src (sergiomalv / none) ChEBI / LIPID MAPS prvsiyan
    (CC BY-NC-SA) вне списка; с --e2-own-fp или --e2-nofp-ours — и строки megayak (наши строки вместо них); с --e2-banks —
    и все сторонние банки Engine 2 (COCONUT prvsiyan, ChEBI / LIPID MAPS prvsiyan и sergiomalv); без флагов — прежние
    сборки, как были."""
    allowed = {d.format(user=user) for d in CLEAN_ALLOWED}
    if pc_ours:
        allowed -= set(PC_OURS_DROP)
    if bio_src is not None:
        allowed.discard(BIO_DATASETS["prvsiyan"])
    if e2_own_fp:
        allowed -= set(E2OWN_DROP)
    if e2_nofp_ours:
        allowed.discard(E2OWN_MEGAYAK)
    if e2_banks:
        allowed -= set(E2BANKS_DROP)
    return allowed


def _stored_names(src: str) -> set[str]:
    """Имена, которым ячейка присваивает значение (на любом уровне вложенности)."""
    return {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def check_clean(nb: dict, meta: dict, user: str, pc_ours: bool = False, pc_e1: bool = False,
                bio_src: str | None = None, e1_own: bool = False, e2_own_fp=None, e2_nofp_ours: str | None = None,
                bench: str | None = None, e2_banks: str | None = None) -> None:
    """Чистая сборка: датасеты только из allowlist, ядра — только наши, моделей Kaggle нет, в коде нет загрузки
    недопустимых весов (CLEAN_FORBIDDEN). --pc-e1: раннер E006 и V3MOD законны, но V3MOD / V3CODE задаёт только
    ячейка PC-E1 (наши модели и MIT-порт; casmi26-v3-models не подключён — allowlist). ChEBI / LIPID MAPS — не больше
    одного датасета. --e1-own: ещё check_e1_own (пути V1FE / v4n нет, банк — только наш S0). e2_own_fp — ссылки
    кернелов --e2-own-fp (FPNet, строки): они законны и с другим владельцем, но только из команды (E2OWN_TEAM и user),
    строк megayak нет (allowlist, E2OWN_FORBIDDEN), ещё check_e2_own_fp. e2_nofp_ours / bench — ссылки кернелов
    --e2-nofp-ours (строки nofp: megayak нет, ещё check_e2_nofp_ours) и --bench: тоже только из команды. e2_banks —
    кернел --e2-banks (банки кандидатов Engine 2): из команды, сторонних банков нет (allowlist), ещё check_e2_banks."""
    if e1_own:
        check_e1_own(nb)
    extra = tuple(k for k in (e2_nofp_ours, bench, e2_banks) if k)
    if e2_own_fp or extra:
        alien = [k for k in tuple(e2_own_fp or ()) + extra if k.split("/")[0] not in set(E2OWN_TEAM) | {user}]
        if alien:
            raise ValueError(f"--clean: ядра --e2-own-fp / --e2-nofp-ours / --bench / --e2-banks не из команды "
                             f"{sorted(set(E2OWN_TEAM) | {user})}: {alien}")
    if e2_own_fp:
        check_e2_own_fp(nb, e2_own_fp)
    if e2_nofp_ours:
        check_e2_nofp_ours(nb, e2_nofp_ours)
    bad = [d for d in meta["dataset_sources"]
           if d not in clean_allowed(user, pc_ours, bio_src, bool(e2_own_fp), bool(e2_nofp_ours), e2_banks=bool(e2_banks))]
    if bad:
        raise ValueError(f"--clean: датасеты вне allowlist: {bad}")
    if e2_banks:
        check_e2_banks(nb, meta, e2_banks)
    bio = [d for d in meta["dataset_sources"] if d in BIO_DATASETS.values()]
    if len(bio) > 1:
        raise ValueError(f"--clean: два датасета ChEBI / LIPID MAPS (find() возьмёт короткий путь): {bio}")
    bad = ([k for k in meta["kernel_sources"] if not k.startswith(f"{user}/") and k not in tuple(e2_own_fp or ()) + extra]
           + list(meta["model_sources"]))
    if bad:
        raise ValueError(f"--clean: чужие ядра или модели: {bad}")
    code, cells = [], []
    for c in nb["cells"]:                       # исходник ячейки + значения её строк (встроенные файлы — без экранирования)
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            cells.append(s)
            code += [s] + [n.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    bad = [t for t in CLEAN_FORBIDDEN + (E2OWN_FORBIDDEN if e2_own_fp or e2_nofp_ours else [])
           if not (pc_e1 and t in PC_E1_TOKENS) and any(t in s for s in code)]
    if bad:
        raise ValueError(f"--clean: в ноутбуке осталась загрузка недопустимых весов: {bad}")
    if pc_e1:
        hosts = [i for i, s in enumerate(cells) if s.startswith(PC_E1_MARK)]
        setters = [i for i, s in enumerate(cells) if {"V3MOD", "V3CODE"} & _stored_names(s)]
        if len(hosts) != 1 or setters != hosts:
            raise ValueError(f"--clean --pc-e1: V3MOD / V3CODE задаёт не только ячейка PC-E1 (ячейки {setters}, PC-E1 "
                             f"{hosts})")


def fill(template: str, values: dict[str, str]) -> str:
    """Подстановка меток за один проход (подставленный текст — встроенные исходники — повторно не просматривается);
    каждая метка — ровно один раз."""
    for tok in values:
        assert template.count(tok) == 1, (tok, template.count(tok))
    return re.sub("|".join(map(re.escape, values)), lambda m: values[m.group(0)], template)


def pc_ours_calib(path: str, pop: tuple[float, int], taut_top: int) -> tuple[str, dict, dict]:
    """--pc-calib: (текст pc_calib.json, гейт, под который она подобрана, её info). Калибровка (casmi.pubchem_channel
    calibrate) переводит rel нашего канала в шкалу A+B под пороги info.gate (rel_th, rel_promo). Настройки прогона, на
    котором она подобрана (info.fit_cfg), сверяются с тем, что ячейка передаст раннеру: cfg (POP_LAM/POP_UNION ячейки
    настройки, --taut-top, прочее — по умолчанию), прибор, имя моделей, delta; модели и их sha256 сверяет сам раннер
    (--strict-calib: на коммите — падение)."""
    from dataclasses import asdict

    from casmi import pubchem_channel as pcc
    text = Path(path).read_text()
    cal = pcc.Calibration(**json.loads(text))
    fit = cal.info.get("fit_cfg")
    if not fit:
        raise ValueError(f"--pc-calib {path}: нет info.fit_cfg — калибровку подбирать по <out>.diag.json раннера")
    cfg = pcc.ChannelCfg(pop_lam=pop[0], pop_union=pop[1], taut_top=taut_top)
    cur = pcc.run_signature(dict(cfg=asdict(cfg), instr=None, name="fpnet", paths=dict(delta=False)))
    skip = ("models", "model_sha256")
    diff = pcc.signature_diff({k: v for k, v in fit.items() if k not in skip},
                              {k: v for k, v in cur.items() if k not in skip})
    if diff:
        raise ValueError(f"--pc-calib {path} подобрана при других настройках раннера:\n  " + "\n  ".join(diff))
    return text, {**pcc.GATE, **(cal.info.get("gate") or {})}, cal.info


def patch_pc_ours(nb: dict, args) -> tuple[list[str], str]:
    """--pc-ours (WP4): ячейка PubChem-канала (маркер PC_RUN_OLD) → PC_OURS_CELL: наш раннер с тем же выходом
    pc_lists.json; REL_TH (из яч. настройки) и порог продвижения rel (литерал 250.0 ячейки слияния) — константы этой
    ячейки: калибровка --pc-calib (гейт, под который она подобрана) или флаги --pc-rel-th / --pc-rel, иначе
    PC_OURS_REL_TH / PC_OURS_REL_PROMO (предварительные). Остальное слияние не меняется; smoke-проверка непустых списков
    PC наблюдателем остаётся. Без --clean из яч. настройки убираются пути v3 (V3CODE/V3MOD). → (датасеты, заметка)."""
    setup = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
                 and PC_OURS_TH_OLD in "".join(c["source"]))
    pm = re.search(r"^POP_LAM, POP_UNION = ([0-9.]+), ([0-9]+)", setup, re.M)
    assert pm, "POP_LAM, POP_UNION не найдены в ячейке настройки"
    pop = (float(pm.group(1)), int(pm.group(2)))
    info = {}
    if args.pc_calib:
        calib, gate, info = pc_ours_calib(args.pc_calib, pop, args.pc_taut_top)
        rel_th, promo = gate["rel_th"], gate["rel_promo"]
        status = (f"calibrated on the pseudo-test ({Path(args.pc_calib).name}: our rel mapped onto the A+B scale of the "
                  f"gate REL_TH {gate['rel_th']:g} / rel {gate['rel_promo']:g}, {info.get('n')} molecules)")
    else:
        calib, rel_th, promo, status = None, PC_OURS_REL_TH, PC_OURS_REL_PROMO, PC_OURS_STATUS_RAW
    if args.pc_rel_th is not None or args.pc_rel is not None:
        rel_th = rel_th if args.pc_rel_th is None else args.pc_rel_th
        promo = promo if args.pc_rel is None else args.pc_rel
        status += f"; thresholds set by flag: REL_TH {rel_th:g}, rel {promo:g}"
    if not rel_th > promo:
        raise ValueError(f"--pc-ours: порог продвижения rel {promo:g} должен быть ниже REL_TH {rel_th:g}")
    cell = fill(PC_OURS_CELL, {
        "__MODULE__": repr((config.PROJECT_ROOT / "src" / "casmi" / "pubchem_channel.py").read_text()),
        "__RUNNER__": repr((config.PROJECT_ROOT / "scripts" / "pc_channel_runner.py").read_text()),
        "__CALIB__": repr(calib), "__TAUT_TOP__": repr(int(args.pc_taut_top)), "__DEADLINE__": repr(PC_OURS_DEADLINE),
        "__WORKERS__": repr(PC_OURS_WORKERS), "__GRACE__": repr(PC_OURS_GRACE), "__REL_TH__": repr(float(rel_th)),
        "__REL_PROMO__": repr(float(promo)), "__STATUS__": repr(status)})
    replace_cell(nb, "## 4. PubChem-only channel", PC_OURS_DOC.replace("__STATUS__", status))
    replace_cell(nb, PC_RUN_OLD, cell)
    patch_cell(nb, PC_OURS_TH_OLD, [(PC_OURS_TH_OLD, PC_OURS_TH_NEW)]
               + ([] if args.clean else [(PC_OURS_V3_OLD, PC_OURS_V3_NEW), PC_OURS_V3_PRINT]))
    patch_cell(nb, PC_REL_OLD, [(PC_REL_OLD, PC_OURS_PROMO_NEW), (PC_OURS_MANIFEST_AT,
                                                                  PC_OURS_MANIFEST_AT + PC_OURS_MANIFEST_ADD)])
    replace_cell(nb, "'''## 8. Gated PubChem merge", PC_OURS_MERGE_DOC.replace("__STATUS__", status))
    note = ("our PubChem-only channel instead of the FPNet A+B runner (WP4): our FPNet (fpnet_f0..f3, Morgan-2048) over the "
            "PubChem store copy in dmitriigluzdov's dataset, E006's list algorithm and output (rewritten after "
            "canqiang's pc_runner / probe core, Apache-2.0; probe core by ahmedberatozer, MIT)"
            + (f", tautomer-canonical bits for the top {args.pc_taut_top}" if args.pc_taut_top else "")
            + f"; gate thresholds REL_TH {rel_th:g} and promotion rel > {promo:g}: {status}")
    return [f"{args.user}/casmi-code", f"{args.user}/casmi-artifacts"], note


def patch_pc_e1(nb: dict, args) -> tuple[list[str], str]:
    """--pc-e1 (план B WP4): перед ячейкой PubChem-канала E006 (маркер PC_RUN_OLD) — ячейка PC-E1 (V3CODE: MIT-порт,
    V3MOD: две наши модели, громкие assert); в самой ячейке канала меняется только строка-описание. Без --clean из ячейки
    настройки убираются пути v3 (с --clean это делает C7_V_OLD). Пороги — E006 (REL_TH 600; rel 250 или --pc-rel), в
    run_manifest — PC_E1_INFO. → (датасеты, заметка)."""
    kernels = pc_e1_kernels(args)
    holdout = getattr(args, "holdout_models", False)   # --holdout-models: оба слота — H первого кернела
    models = (HOLDOUT_FILE, HOLDOUT_FILE) if holdout else PC_E1_MODELS
    i_pc = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and PC_RUN_OLD in "".join(c["source"]))
    cell = fill(PC_E1_CELL, {"__KERNELS__": repr(kernels), "__MODELS__": repr(models), "__CODE__": repr(PC_E1_CODE),
                             "__REL_PROMO__": repr(float(250.0 if args.pc_rel is None else args.pc_rel))})
    if holdout:
        cell = _subst(cell, [(HOLDOUT_PC_SHA_OLD, HOLDOUT_PC_SHA_NEW)])
    assert cell.startswith(PC_E1_MARK)
    nb["cells"].insert(i_pc, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                              "source": cell.splitlines(keepends=True)})
    patch_cell(nb, PC_RUN_OLD, [(PC_E1_DOC_OLD, HOLDOUT_PC_DOC if holdout else PC_E1_DOC_NEW)])
    if not args.clean:
        patch_cell(nb, PC_OURS_TH_OLD, [(PC_OURS_V3_OLD, PC_E1_V3_NEW), PC_OURS_V3_PRINT])
    patch_cell(nb, PC_REL_OLD, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + PC_E1_MANIFEST_ADD)])
    note = (f"E006's PubChem-only channel unchanged (pc_runner, probe core, V17 popularity patch) on our FPNet pair of the "
            f"same architecture instead of ahmedberatozer's FPNet A+B: fpnet_0 = {models[0]} ({kernels[0]}), "
            f"fpnet_1 = {models[1]} ({kernels[1]}), "
            + ("both our holdout model H without fold 0 and our validation splits (--holdout-models), " if holdout else "")
            + f"trained with our own loop on train.parquet; its casmi modules "
            f"come from our MIT port {args.user}/{PC_E1_CODE}; gate thresholds as in E006 (REL_TH 600, promotion "
            f"rel > {250.0 if args.pc_rel is None else args.pc_rel:g})")
    return [f"{args.user}/{PC_E1_CODE}"], note


def e1_own_find_names() -> tuple[str, ...]:
    """Имена, которые find() E006 / Engine 2 ищут по всем датасетам: во входах E1-OWN (порт, выходы кернелов) их нет."""
    return tuple(sorted(set(BIO_FIND_NAMES) | set(E1_OWN_FIND_EXTRA)))


def _subst(s: str, pairs) -> str:
    """Замены pairs в строке s, каждая — ровно одно вхождение (как patch_cell, но для шаблона)."""
    for old, new in pairs:
        assert s.count(old) == 1, (old[:60], s.count(old))
        s = s.replace(old, new)
    return s


def e1_bank_spec(args) -> tuple[tuple[str, str, str], ...]:
    """Банк FPNet E1-lite: ((имя, кернел, файл его выхода), ...), S0 первой. S0 и H — из кернела слота S0 (--e1-own),
    S1 — из второго кернела --pc-e1 (без него — casmi-e1fpnet-s1). Без --e1-bank — один S0 (сборка прежняя)."""
    kern = {"S0": args.e1_own[0], "H": args.e1_own[0], "S1": args.pc_e1[1] if args.pc_e1 else PC_E1_KERNELS[1]}
    return tuple((n, kern[n], E1_BANK_FILES[n]) for n in (getattr(args, "e1_bank", None) or ["S0"]))


def e1_bank_label(args) -> str | None:
    """'S0 + S1 + H' для банка из нескольких моделей; None — банк один S0 (тексты сборки прежние)."""
    bank = e1_bank_spec(args)
    return " + ".join(n for n, _, _ in bank) if len(bank) > 1 else None


def e1_bank_kernels(args) -> list[str]:
    """Кернелы моделей банка без повторов, в порядке банка."""
    return list(dict.fromkeys(k for _, k, _ in e1_bank_spec(args)))


def patch_e1_own(nb: dict, args) -> tuple[list[str], str]:
    """--e1-own (WP7): Engine 1 = E1-lite на наших весах — по шапке src/casmi/e1/rank.py. Перед ячейкой кода движка —
    ячейка E1-OWN (порт MIT, S0, ранкер: громкие assert; E1CODE/casmi/e1 — ссылки на модули порта); ячейка кода движка —
    наш порт вместо V4CODE, без fe_v4; ячейка движка — Engine без V1FE, банк ровно S0, наш ранкер (rank_score E006);
    BASE — Engine.run + rank_score(X, FEATURES), POOLPOP как в E006; ICE — del E, bank; run_manifest — families=[] и
    E1_OWN_INFO. Без --clean из ячейки настройки убираются пути v4b и проверка MANIFEST (пути v3 остаются; с --clean это
    делают C7_V_OLD / C7_MAN_OLD). --robust: модуль порта с max(set(adducts), …) — копией с правкой, а не ссылкой.
    --e1-bank (больше одной модели): ячейка E1-OWN ищет каждую модель банка (E1_BANK_CELL), ячейка движка грузит их
    одним ModelBank(_bank) с проверкой путей и nbits и замером цены банка (E1_BANK_ENGINE_NEW). --e1-rank-kernel:
    второй кернел и имя pickle ранкера (args.e1_rank_file). Без этих флагов — побайтно прежнее. Описание раздела 5
    называет кернелы args.e1_own как есть (со слагами по умолчанию — текст E1_OWN_DOC). → (датасеты, заметка)."""
    kernels = tuple(args.e1_own)
    holdout = getattr(args, "holdout_models", False)   # --holdout-models: банк — H того же кернела вместо S0
    files = (HOLDOUT_FILE if holdout else E1_OWN_FILES[0], getattr(args, "e1_rank_file", None) or E1_OWN_FILES[1])
    bank, label = e1_bank_spec(args), e1_bank_label(args)
    doc = E1_OWN_DOC
    if holdout:
        doc = _subst(doc, [HOLDOUT_E1_DOC])
    if label:
        doc = _subst(doc, [(E1_BANK_DOC_OLD, f"Its FPNet bank averages our models {label} ("
                            + ", ".join(f"`{k}`" for k in e1_bank_kernels(args)) + ";\nour training loop on "
                            "`train.parquet`)")])
    doc = doc.replace("(`casmi-e1fpnet-hs0`, our training", f"(`{kernels[0]}`, our training").replace(
        "(`casmi-e1rank`, trained", f"(`{kernels[1]}`, trained")
    replace_cell(nb, "## 5. Engine 1:", doc)
    i_code = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
                  and "from casmi.build import build_spec_cache" in "".join(c["source"]))
    values = {"__KERNELS__": repr(kernels), "__FILES__": repr(files),
              "__CODE__": repr(PC_E1_CODE), "__MODULES__": repr(E1_OWN_MODULES),
              "__LICENSE__": repr(E1_OWN_LICENSE), "__WEIGHTS__": repr(E1_OWN_WEIGHTS),
              "__BAD_FILES__": repr(E1_OWN_BAD_FILES), "__FIND_NAMES__": repr(e1_own_find_names()),
              "__TIE_FIX__": repr(bool(args.robust))}
    if label:
        values["__BANK__"] = repr(bank)
    cell = fill(_subst(E1_OWN_CELL, E1_BANK_CELL) if label else E1_OWN_CELL, values)
    assert cell.startswith(E1_OWN_MARK)
    nb["cells"].insert(i_code, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                "source": cell.splitlines(keepends=True)})
    patch_cell(nb, "from casmi.build import build_spec_cache", E1_OWN_CACHE)
    replace_cell(nb, "import v1engine", _subst(E1_OWN_ENGINE, [
        ("= our S0 only (no fallback)", f"= our {label} (logits averaged; no fallback)"),
        (E1_BANK_ENGINE_OLD, E1_BANK_ENGINE_NEW)]) if label else
        _subst(E1_OWN_ENGINE, HOLDOUT_E1_ENGINE) if holdout else E1_OWN_ENGINE)
    patch_cell(nb, "## 6. Main candidate lists", [(E1_OWN_BASE_DOC[0][0], E1_OWN_BASE_DOC[0][1].replace(
        "our FPNet S0", f"our FPNets {label} with averaged logits")), E1_OWN_BASE_DOC[1]] if label else
        [(E1_OWN_BASE_DOC[0][0], _subst(E1_OWN_BASE_DOC[0][1], [HOLDOUT_E1_BASE_DOC])), E1_OWN_BASE_DOC[1]] if holdout
        else E1_OWN_BASE_DOC)
    patch_cell(nb, "POOLPOP_MU = 0.15", E1_OWN_BASE)
    patch_cell(nb, NO_E1_DEL_OLD, [(NO_E1_DEL_OLD, E1_OWN_DEL_NEW)])
    patch_cell(nb, NO_E1_MAN_OLD, [(NO_E1_MAN_OLD, E1_OWN_MAN_NEW)])
    if not args.clean:                          # с --clean ячейку настройки правят C7_V_OLD / C7_MAN_OLD (build)
        patch_cell(nb, E1_OWN_V4_OLD, [(E1_OWN_V4_OLD, E1_OWN_V4_NEW), (C7_MAN_OLD, E1_OWN_C7_MAN_NEW)])
    nobce = [n for n, _, _ in bank if n in E1_BANK_NO_BCE] if label else []
    bank_txt = (" + ".join(f"{f} ({k})" for _, k, f in bank) + f", logits averaged: FPNet inference x{len(bank)}"
                + (f" ({' and '.join(nobce)} trained without the BCE term, --w-bce 0: its raw logits are not anchored "
                   "as probability logits and may dominate the plain mean, while the E1-lite ranker was trained on "
                   "simulation rows of H alone)"
                   if nobce else "") if label else f"{files[0]} ({kernels[0]})"
                + (", our holdout model without fold 0 and our validation splits (--holdout-models)" if holdout else ""))
    note = (f"engine 1 as E1-lite on our weights instead of ahmedberatozer's v4n: his v1 engine code (MIT) from our port "
            f"{args.user}/{PC_E1_CODE}, FPNet bank = our {bank_txt}, ranker = our LightGBM E1-lite "
            f"on the engine's 94 features ({files[1]}, {kernels[1]}); no fe_v4 feature families, no FPNet A/B/D, "
            "no fragnet / derivation priors; the pool popularity re-rank of the base lists is kept (weight 0.15)"
            + ("; the engine picks the adduct of a merged spectrum deterministically (max over the list, not over a "
               "set: robustness)" if args.robust else ""))
    return [f"{args.user}/{PC_E1_CODE}"], note


def check_e1_own(nb: dict) -> None:
    """--e1-own: путь V1FE / v4n не уцелел (по AST кода ячеек, без комментариев и строк): нет имён E1_OWN_NAMES_GONE
    (обёртка V, MANIFEST, v1engine, пути v4b), casmi импортируется только как casmi.e1.* (и сам пакет casmi — обёртка
    E1CODE), ровно одна ячейка E1-OWN задаёт E1CODE, банк FPNet — один вызов ModelBank([_s0]) в ячейке движка, и только
    там присваивается bank; банк из нескольких моделей (--e1-bank) — один вызов ModelBank(_bank) там же, _bank
    присваивается только там и ровно E1_BANK_ASSIGN (пути из E1_OWN_INFO['bank']) рядом с проверками E1_BANK_ENGINE_NEW,
    E1_OWN_BANK — только в ячейке E1-OWN. Иначе ValueError."""
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    bad = []
    for i, s in cells:
        tree = ast.parse(s)
        gone = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & set(E1_OWN_NAMES_GONE))
        if gone:
            bad.append((i, gone))
        for n in ast.walk(tree):
            mods = ([n.module or ""] if isinstance(n, ast.ImportFrom)
                    else [a.name for a in n.names] if isinstance(n, ast.Import) else [])
            for m in mods:
                if m in ("v1engine", "fe_v4") or m.startswith(("fe_v4.", "hooks_v1")) or (
                        m.startswith("casmi.") and not (m == "casmi.e1" or m.startswith("casmi.e1."))) or (
                        m == "casmi" and isinstance(n, ast.ImportFrom)):
                    bad.append((i, f"import {m}"))
    hosts = [i for i, s in cells if s.startswith(E1_OWN_MARK)]
    setters = [i for i, s in cells if "E1CODE" in _stored_names(s)]
    banks = [i for i, s in cells if "bank" in _stored_names(s)]
    calls = [(i, ast.unparse(n)) for i, s in cells for n in ast.walk(ast.parse(s))
             if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] == "ModelBank"]
    engine = [i for i, s in cells if s.startswith(E1_OWN_ENGINE.split("\n")[0])]
    lists = [i for i, s in cells if "_bank" in _stored_names(s)]          # --e1-bank: список путей банка
    bank_sets = [i for i, s in cells if "E1_OWN_BANK" in _stored_names(s)]
    ok_bank = len(engine) == 1 and banks == engine and "\n_s0 = E1_OWN_INFO['s0']['path']\n" in dict(cells)[engine[0]]
    if ok_bank and calls == [(engine[0], "fpnet.ModelBank([_s0], device=dev)")]:
        ok_bank = not lists and not bank_sets
    elif ok_bank and calls == [(engine[0], E1_BANK_CALL)]:
        src = dict(cells)[engine[0]]
        tree = ast.parse(src)
        stores = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "_bank" and isinstance(n.ctx, ast.Store)]
        assigns = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(t in stores for t in n.targets)]
        ok_bank = (lists == engine and len(stores) == 1 and assigns == [E1_BANK_ASSIGN] and E1_BANK_ENGINE_NEW in src
                   and bank_sets == hosts)
    else:
        ok_bank = False
    if bad or len(hosts) != 1 or setters != hosts or not ok_bank:
        raise ValueError(f"--e1-own: в ноутбуке остался путь Engine 1 v4n или банк / E1CODE задаётся не там: имена и "
                         f"импорты {bad}; ячейка E1-OWN {hosts}, E1CODE {setters}; ячейка движка {engine}, bank {banks}, "
                         f"ModelBank {calls}, _bank {lists}, E1_OWN_BANK {bank_sets}")


def patch_bio(nb: dict, args) -> str:
    """--bio-src sergiomalv / none: Engine 2 без ChEBI / LIPID MAPS prvsiyan. sergiomalv — ячейка проверки датасета перед
    ячейкой Engine 2 (код Engine 2 тот же); none — блок BIO вырезан из встроенного casmi_engine.py. Датасеты — в build().
    → заметка."""
    patch_cell(nb, BIO_DOC_OLD, [(BIO_DOC_OLD, BIO_DOC_NEW[args.bio_src])])
    if args.bio_src == "none":
        patch_literal(nb, "ENG_FILES = {", "def build_pool(", [(BIO_BLOCK_OLD, BIO_BLOCK_NONE)])
        return "engine 2 without the ChEBI/LIPID MAPS structures (pool: COCONUT and the training structures)"
    i_eng = next(i for i, c in enumerate(nb["cells"])
                 if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    nb["cells"].insert(i_eng, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                               "source": fill(BIO_CHECK_CELL, {"__FIND_NAMES__": repr(BIO_FIND_NAMES)})
                               .splitlines(keepends=True)})
    return (f"engine 2's ChEBI/LIPID MAPS structures from {BIO_DATASETS['sergiomalv']} instead of "
            f"{BIO_DATASETS['prvsiyan']} (engine code unchanged)")


def patch_e2_depth(nb: dict, args) -> str:
    """--e2-depth N: max_depth=N в RANK.GBM (casmi_engine.py) и CFG.GBM (pv.py) литералов ENG_FILES; в eng_runner —
    assert до E.main и печать в конце. → заметка."""
    n = int(args.e2_depth)
    gbm = E2_DEPTH_GBM.replace("max_depth=6,", f"max_depth={n},")
    assert gbm != E2_DEPTH_GBM
    for _name, anchor in E2_DEPTH_FILES:
        patch_literal(nb, "ENG_FILES = {", anchor, [(E2_DEPTH_GBM, gbm)])
    patch_literal(nb, "ENG_FILES = {", E2_DEPTH_RUNNER_ANCHOR, [
        (E2_DEPTH_RUNNER_OLD, E2_DEPTH_RUNNER_OLD + E2_DEPTH_RUNNER_CHECK.format(n=n)),
        (E2_DEPTH_DONE_OLD, E2_DEPTH_DONE_OLD + E2_DEPTH_DONE_PRINT)])
    return (f"engine 2's HistGradientBoosting rankers with max_depth {n} instead of 6 (RANK.GBM and CFG.GBM; "
            "dmitriigluzdov/casmi-26-from-spectra-to-structures v51"
            + ("; in this build only the nofp ranker runs" if args.e2_nofp else "") + ")")


def e2own_refs(args) -> tuple[str, str]:
    """Кернелы --e2-own-fp как ссылки kernel_sources: слаг без владельца — '<user>/<слаг>', '<owner>/<слаг>' — как есть
    (кернел сокомандника)."""
    return tuple(k if "/" in k else f"{args.user}/{k}" for k in args.e2_own_fp)


def e2own_family(fp_kernel: str) -> str:
    """Семейство FPNet кернела обучения: 'long' у кернела полного расписания (casmi-pvfp-long*), иначе 'ours'."""
    return "long" if fp_kernel.split("/")[-1].startswith(E2OWN_LONG_SLUG) else "ours"


def e2own_models(fp_kernel: str) -> tuple[str, str]:
    """Имена (single, merged) FPNet в выходе кернела обучения: fp_*_long.pt у кернела полного расписания
    (casmi-pvfp-long*), иначе fp_*_ours.pt."""
    return E2OWN_MODELS[e2own_family(fp_kernel)]


def e2own_allowed(family: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """allowlist (fnmatch) выходов кернелов (FPNet, строки): FPNet своего семейства и их логи, pvfp_summary.json,
    промежуточные interim_fp_*.pt и W&B offline (wandb/, задание C); строки — три файла casmi.e2rows.merge (и без
    --pairtail) и справка кернела сборки; оба — служебные файлы Kaggle."""
    fp = tuple(f"{p}{m[:-len('.pt')]}{ext}" for m in E2OWN_MODELS[family]
               for p, ext in (("", ".pt"), ("", ".log"), ("interim_", ".pt")))
    return (fp + ("pvfp_summary.json", "wandb/*") + E2OWN_KAGGLE_META,
            tuple(r[1] for r in E2OWN_ROWS) + E2OWN_ROWS_EXTRA + E2OWN_KAGGLE_META)


def e2own_rows(pairtail: bool) -> tuple:
    """Строки, которые читает рантайм: pv и nofp всегда, PairTail — только с --pairtail."""
    return tuple(r for r in E2OWN_ROWS if pairtail or r[0] != "pair")


def e2own_find_names() -> tuple[str, ...]:
    """Имена, которых не должно быть во входах E2-OWN-FP: всё, что find() E006 / Engine 2 ищут по всем датасетам."""
    return tuple(sorted(set(e1_own_find_names()) | {"bio_fp.npy", "bio_mass.npy", "bio_meta.pkl"} | set(E2OWN_BAD_FILES)))


def pairtail_source(e2_own_fp: bool) -> str:
    """Код PairTail в ячейке Engine 2: E006 (строки megayak sim_rank_rows_fppair) или с --e2-own-fp — наши строки."""
    return _subst(PAIRTAIL, E2OWN_PAIRTAIL) if e2_own_fp else PAIRTAIL


def eng_sources(nb: dict) -> tuple[str, dict[str, str]]:
    """(исходник ячейки Engine 2, {файл: встроенный исходник} — ENG_FILES и eng_runner.py)."""
    s = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    out = {}
    for node in ast.parse(s).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ENG_FILES":
            out.update(ast.literal_eval(node.value))
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.args
              and isinstance(node.value.args[0], ast.Constant) and "eng_runner.py" in ast.get_source_segment(s, node)):
            out["eng_runner.py"] = node.value.args[0].value
    return s, out


def patch_e2_own_fp(nb: dict, args) -> tuple[list[str], str]:
    """--e2-own-fp (WP8, шаги 1–6 шапки src/casmi/e2rows.py): перед ячейкой Engine 2 — ячейка E2-OWN-FP (поиск наших
    FPNet и строк, громкие assert, JSON путей); в литералах eng_runner — FPNet и строки из JSON (не find()); в
    casmi_engine — _ours_rows на каждом fit_* и проверка FPNet после load_fp_models; run_manifest — E2_OWN_FP_INFO;
    описание Engine 2. PairTail (если --pairtail) уже вставлен pairtail_source(True). → (ядра, заметка)."""
    refs, models, family = e2own_refs(args), e2own_models(args.e2_own_fp[0]), e2own_family(args.e2_own_fp[0])
    rows = e2own_rows(args.pairtail)
    patch_literal(nb, "ENG_FILES = {", "fp_models = sorted(p for p in glob.glob(", [
        (E2OWN_RUNNER_FP_OLD, E2OWN_RUNNER_FP_NEW.replace("__NAMES__", repr(list(models)))), E2OWN_RUNNER_MAIN])
    patch_literal(nb, "ENG_FILES = {", "def fit_pv_rankers(", E2OWN_ENGINE)
    if args.pairtail:                           # ворота PairTail — в конце ячейки Engine 2, вне try
        patch_cell(nb, "ENG_FILES = {", [(E2OWN_PT_GATE_AT, E2OWN_PT_GATE_AT + E2OWN_PT_GATE)])
    cell = fill(E2OWN_CELL, {"__KERNELS__": repr(refs), "__MODELS__": repr(models), "__ROWS__": repr(rows),
                             "__DROPPED__": repr(E2OWN_DROPPED_DIRS), "__BAD_FILES__": repr(E2OWN_BAD_FILES),
                             "__FIND_NAMES__": repr(e2own_find_names()), "__FAMILY__": repr(family),
                             "__ALLOWED__": repr(e2own_allowed(family)), "__HOLD_RE__": repr(E2OWN_HOLD_RE)})
    assert cell.startswith(E2OWN_MARK)
    i_eng = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    nb["cells"].insert(i_eng, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                               "source": cell.splitlines(keepends=True)})
    patch_cell(nb, PC_OURS_MANIFEST_AT, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + E2OWN_MANIFEST_ADD)])
    files = ", ".join(f"`{r[1]}`" for r in rows)
    patch_cell(nb, E2OWN_DOC[0][0], [(old, new.replace("__FP__", args.e2_own_fp[0]).replace("__ROWS__", args.e2_own_fp[1])
                                      .replace("__FILES__", files).replace(
                                          "__PT__", " and a PairTail LambdaRank tail (weight 0.15, engine-2 top-1 kept)"
                                          if args.pairtail else "")) for old, new in E2OWN_DOC])
    note = (f"engine 2 on our fingerprint models and ranker rows (WP8): FPNet {models[0]} + {models[1]} "
            f"({args.e2_own_fp[0]}; prvsiyan's architecture and published training script, Apache-2.0, trained by us on "
            f"our data preparation) and our simulated ranker rows ({args.e2_own_fp[1]}; FP columns from our holdout FPNets): "
            "the pv ranker on rank_train_ours.npz, the nofp ranker on sim_rank_rows_nofp_ours.npz"
            + (", PairTail on e2_pair_rows_ours.npz" if args.pairtail else "")
            + "; prvsiyan's FPNet and rank_train.npz and megayak's ranker rows are not attached")
    return list(refs), note


def _e2own_fail(msg: str) -> None:
    raise ValueError(f"--e2-own-fp: {msg}")


def check_e2_own_fp(nb: dict, refs) -> None:
    """--e2-own-fp: ровно одна ячейка E2-OWN-FP, перед Engine 2, и только она задаёт CASMI_E2_OWN_FP; её кернелы, имена
    FPNet и строк — как у refs (PairTail — по наличию его кода); eng_runner берёт FPNet и строки из JSON (E.main —
    E2_OWN['nofp'], E2_OWN['rank_train'], fp_models = list(E2_OWN['fp_models'])), каждый вызов fit_* движка — на
    _ours_rows(…, своё имя), PairTail — вариант с нашими строками. Иначе ValueError."""
    refs = tuple(refs)
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    hosts = [i for i, s in cells if s.startswith(E2OWN_MARK)]
    setters = [i for i, s in cells for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Assign)
               and any(ast.unparse(t) == f"os.environ[{E2OWN_JSON_ENV!r}]" for t in n.targets)]
    eng = [i for i, s in cells if "ENG_FILES = {" in s]
    if len(hosts) != 1 or setters != hosts or len(eng) != 1 or not hosts[0] < eng[0]:
        _e2own_fail(f"ячейка E2-OWN-FP {hosts}, CASMI_E2_OWN_FP задают {setters}, Engine 2 {eng}")
    cell, src = eng_sources(nb)
    pairtail = "# PAIRTAIL (kratosyan)" in cell
    family = e2own_family(refs[0])
    host = dict(cells)[hosts[0]]
    for names, want in (("(E2_OWN_FP_KERNELS, E2_OWN_FP_MODELS, E2_OWN_FP_ROWS)",
                         (refs, e2own_models(refs[0]), e2own_rows(pairtail))),
                        ("(E2_OWN_FP_FAMILY, E2_OWN_FP_ALLOWED, E2_OWN_FP_HOLD_RE)",
                         (family, e2own_allowed(family), E2OWN_HOLD_RE))):
        got = [ast.literal_eval(n.value) for n in ast.parse(host).body if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == names]
        if got != [want]:
            _e2own_fail(f"ячейка E2-OWN-FP ищет {got}, ожидалось {want}")
    want = (refs, e2own_models(refs[0]))
    run, engine = src["eng_runner.py"], src["casmi_engine.py"]
    fp_new = E2OWN_RUNNER_FP_NEW.replace("__NAMES__", repr(list(want[1])))
    tree, own = ast.parse(run), ("fp_models", "E2_OWN")
    stores = [ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id in own for t in n.targets)]
    # и никаких правок после чтения JSON: присваивание элементу / +=, вызов метода (update, append, …), del
    edits = [ast.unparse(n) for n in ast.walk(tree)
             if (isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del))
                 and ast.unparse(n.value) in own)
             or (isinstance(n, ast.AugAssign) and ast.unparse(n.target) in own)
             or (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and ast.unparse(n.func.value) in own)]
    mains = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "E.main"]
    main_args = [ast.unparse(a) for a in mains[0].args[3:6]] if len(mains) == 1 else None
    if (run.count(fp_new) != 1 or edits
            or stores != ["json.load(open(os.environ['CASMI_E2_OWN_FP']))", "list(E2_OWN['fp_models'])"]
            or main_args != ["E2_OWN['nofp']", "E2_OWN['rank_train']", "fp_models"]):
        _e2own_fail(f"eng_runner берёт FPNet / строки не из ячейки E2-OWN-FP: {stores}, правки {edits}, "
                    f"E.main(…{main_args}…)")
    names = {"fit_rankers": "sim_rank_rows_nofp_ours.npz", "fit_pv_rankers": "rank_train_ours.npz",
             "fit_lambda_rankers": "e2_pair_rows_ours.npz"}
    calls = [ast.unparse(n) for n in ast.walk(ast.parse(engine)) if isinstance(n, ast.Call)
             and ast.unparse(n.func) in names]
    ok = [f"{f}(_ours_rows({a}, {n!r}))" for f, a, n in (("fit_rankers", "our_rank_path", names["fit_rankers"]),
                                                          ("fit_pv_rankers", "pv_rank_path", names["fit_pv_rankers"]))]
    if sorted(calls) != sorted(ok) or engine.count(E2OWN_ROWS_FN) != 1 or E2OWN_ENGINE[1][1] not in engine:
        _e2own_fail(f"движок обучает ранкеры не на _ours_rows / нет проверки FPNet: {calls}")
    if pairtail and (pairtail_source(True) not in cell or "sim_rank_rows_fppair" in cell):
        _e2own_fail("PairTail не на наших строках e2_pair_rows_ours.npz")
    if pairtail and (cell.count(E2OWN_PT_GATE) != 1 or not cell.endswith(E2OWN_PT_GATE_AT + E2OWN_PT_GATE)):
        _e2own_fail("нет ворот PairTail вне try в конце ячейки Engine 2")
    if not pairtail and ("fit_lambda_rankers" in cell or "_pt_gate" in cell):
        _e2own_fail("код PairTail без маркера PAIRTAIL")


def fix_adduct_ties(nb: dict) -> int:
    """max(set(adducts), key=adducts.count) → max(adducts, key=adducts.count) во всех ячейках кода, включая встроенные
    исходники (в шаблоне нет кавычек и обратных косых — во встроенном литерале он записан так же). → число замен."""
    n = 0
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s, k = ADDUCT_TIE_RE.subn(r"max(adducts,\1key=adducts.count)", "".join(c["source"]))
            if k:
                c["source"], n = s.splitlines(keepends=True), n + k
    return n


def patch_robust(nb: dict) -> list[str]:
    """--robust: PYTHONHASHSEED=0 первой ячейкой кода; ячейка rank2 (если есть) — в try/except с возвратом выхода E006;
    детерминированный аддукт объединённого спектра во встроенном коде (если шаблон есть). → заметки."""
    notes = ["robustness: PYTHONHASHSEED=0 for all subprocesses"]
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]) == E2RANK2_CELL]
    assert len(hit) <= 1
    if hit:
        hit[0]["source"] = (E2RANK2_ROBUST_HEAD + textwrap.indent(E2RANK2_CELL, "    ")
                            + E2RANK2_ROBUST_TAIL).splitlines(keepends=True)
        notes.append("the rank-2 cell falls back to E006's submission.csv if it fails")
    n = fix_adduct_ties(nb)
    if n:
        notes.append(f"deterministic adduct of merged spectra (max over the list, not over a set; {n} places)")
    i0 = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    nb["cells"].insert(i0, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": ROBUST_SEED_CELL.splitlines(keepends=True)})
    return ["; ".join(notes)]


def embedded_module(nb: dict, name: str) -> str:
    """Исходник модуля из словаря EMBED ноутбука huseyinemreaksoy."""
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or "EMBED = {" not in src:
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMBED":
                return ast.literal_eval(node.value)[name]
    raise KeyError(name)


def patch_cell(nb: dict, marker: str, pairs: list[tuple[str, str]]) -> None:
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, (marker, len(hit))
    s = "".join(hit[0]["source"])
    for old, new in pairs:
        assert s.count(old) == 1, (marker, old[:60], s.count(old))
        s = s.replace(old, new)
    hit[0]["source"] = s.splitlines(keepends=True)


# --own-gl (SIM-4, docs/own-glacier-runner.md §4): GLACIER на своём раннере kratosyan/casmi-glr (MIT, clean-room по
# docs/glr-spec.md) вместо обёртки casmi26-glacier (gl_runner.py / gl_fuse.py / shim, лицензия не объявлена); чекпойнт —
# наш экспорт официального ms-pred GLACIER_checkpoint/best.ckpt (выход кернела <user>/casmi-glacier-ckpt,
# scripts/prepare_kaggle_glckpt.py; sha256 сверяет раннер), casmi26-glacier не подключается. Пины — из закоммиченного
# снимка scripts/glr_release.json (prepare_kaggle_glr.py dataset --release), не из src: ноутбук сверяет sha манифеста и
# всех файлов датасета до run_gl. c16g (25.10, LB) — историческая сборка: casmi-glr bb9e5e79… + чекпойнт casmi26-glacier.
GLR_RELEASE = config.PROJECT_ROOT / "scripts" / "glr_release.json"
OWN_CKPT_KERNEL = "casmi-glacier-ckpt"
OWN_CKPT_GLOB = "casmi-glacier-ckpt/**/ckpt/glacier.pt"
OWN_CKPT_DROP = ["ahmedberatozer/casmi26-glacier"]
OWN_GL_OLD = """    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
"""
OWN_GL_NEW = """    # OWN-GL (kratosyan, --own-gl): свой раннер GLACIER kratosyan/casmi-glr (MIT; clean-room по поведенческой спецификации)
    # вместо обёртки casmi26-glacier; чекпойнт — наш экспорт официального ms-pred GLACIER_checkpoint/best.ckpt (кернел
    # kratosyan/casmi-glacier-ckpt; sha256 сверяет раннер), casmi26-glacier не подключён. Версия датасета и все его файлы
    # сверяются до run_gl: сбой -> GL FAILED и громкая проверка meta GL ниже.
    import shutil as _glr_sh, importlib.util as _glr_iu
    GLR_MANIFEST_SHA256 = '__MANIFEST__'
    _glr_man = find('casmi-glr/**/glr_manifest.json')
    assert sha256(_glr_man) == GLR_MANIFEST_SHA256, ('OWN-GL: casmi-glr не той версии', _glr_man)
    GLR_DIR = os.path.dirname(_glr_man)
    for _glr_r, _glr_h in json.load(open(_glr_man))['files'].items():
        assert sha256(os.path.join(GLR_DIR, _glr_r)) == _glr_h['sha256'], ('OWN-GL: файл casmi-glr', _glr_r)
    GL_PKG = '/tmp/glr_pkg'
    os.makedirs(os.path.join(GL_PKG, 'ckpt'), exist_ok=True)
    _glr_sh.copyfile(os.path.join(GLR_DIR, 'glr_facade.py'), os.path.join(GL_PKG, 'gl_runner.py'))
    for _glr_s, _glr_d in ((os.path.join(GLR_DIR, 'glr'), os.path.join(GL_PKG, 'glr')),
                           (find('__CKPT__'), os.path.join(GL_PKG, 'ckpt', 'glacier.pt'))):
        if not os.path.lexists(_glr_d):
            os.symlink(_glr_s, _glr_d)
    _glr_spec = _glr_iu.spec_from_file_location('glr_fuse', os.path.join(GLR_DIR, 'glr', 'fuse.py'))
    gl_fuse = _glr_iu.module_from_spec(_glr_spec)
    sys.modules['glr_fuse'] = gl_fuse
    _glr_spec.loader.exec_module(gl_fuse)
    GLR_INFO = dict(kind='own', manifest_sha256=GLR_MANIFEST_SHA256,
                    facade_sha256=sha256(os.path.join(GL_PKG, 'gl_runner.py')))
    print('OWN-GL casmi-glr', GLR_DIR, GLR_INFO, flush=True)
"""
OWN_GL_N1_OLD = ("N1_GL_RUNNER_SHA256 = '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca'   "
                 "# casmi26-glacier gl_runner.py (B1 MANIFEST, bench)\n")
OWN_GL_N1_NEW = ("N1_GL_RUNNER_SHA256 = '{facade}'   # OWN-GL (kratosyan): glr_facade.py casmi-glr "
                 "(E006: 5c4f7431… casmi26-glacier)\n")
OWN_GL_MANIFEST_ADD = ("               gl_runner=(dict(GLR_INFO, loads=gl_fuse.loads_audit(GL_PKG)) if 'GLR_INFO' in globals() "
                       "else None),   # OWN-GL (kratosyan)\n")
OWN_GL_HDR = ("GLACIER — ms-pred (MIT), пакет casmi26-glacier ahmedberatozer.",
              "GLACIER — ms-pred (MIT), раннер — наш casmi-glr (OWN-GL).")
OWN_GL_N1_ATTR = ("Proxies are scored by the attached `casmi26-glacier` package (see the\n  ICEBERG / GLACIER bullets).\n",
                  "Proxies are scored by our GLACIER runner `casmi-glr` (see the\n  ICEBERG / GLACIER bullets).\n")
OWN_GL_ATTR = ("""ICEBERG/GLACIER inference packages `casmi26-iceberg` /
  `casmi26-glacier`, repackaged by ahmedberatozer; the licence of their wrapper code (ice_runner, fuse, gl_runner, shim)
  is not stated (being clarified).
""", """ICEBERG inference package `casmi26-iceberg`,
  repackaged by ahmedberatozer; the licence of its wrapper code (ice_runner, fuse, shim) is not stated (being clarified).
  GLACIER runs on our own runner `casmi-glr` (MIT: a clean-room implementation of the wrapper interface from a
  behavioural specification; spectral kernels copied from ahmedberatozer's MIT `casmi` package; vendored ms-pred and
  LinSATNet, MIT). Its GLACIER checkpoint is our own export of the official ms-pred `GLACIER_checkpoint/best.ckpt`
  (kernel `casmi-glacier-ckpt`: downloaded from the ms-pred README link, sha256-pinned, tensors unchanged);
  `casmi26-glacier` is not attached.
""")
OWN_GL_NOTE = ("GLACIER runs on our own runner kratosyan/casmi-glr (MIT; clean-room implementation of the casmi26-glacier "
               "wrapper interface, dataset version and files sha256-checked before the run) with our own export of the "
               "official ms-pred GLACIER checkpoint (kernel kratosyan/casmi-glacier-ckpt); casmi26-glacier is not attached")


def glr_release() -> dict:
    """Снимок выпущенной версии casmi-glr (scripts/glr_release.json): sha манифеста и фасада."""
    if not GLR_RELEASE.is_file():
        raise ValueError(f"--own-gl: нет {GLR_RELEASE} (python scripts/prepare_kaggle_glr.py dataset --user … --release)")
    rel = json.loads(GLR_RELEASE.read_text())
    for k in ("manifest_sha256", "facade_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(rel.get(k, ""))):
            raise ValueError(f"--own-gl: {GLR_RELEASE}: {k} не sha256")
    return rel


def patch_own_gl(nb: dict, args) -> str:
    """--own-gl: три строки подключения обёртки (яч. ICE/GLACIER) → OWN_GL_NEW с пинами снимка; run_manifest.gl_runner.
    Правка блока N1 (N1_GL_RUNNER_SHA256) — в n1a_edits, тексты — в n1a_block / n1_attr / атрибуции. Вызывается после
    patch_n1. → заметка первой ячейки."""
    rel = glr_release()
    patch_cell(nb, OWN_GL_OLD, [(OWN_GL_OLD, fill(OWN_GL_NEW, {"__MANIFEST__": rel["manifest_sha256"],
                                                              "__CKPT__": OWN_CKPT_GLOB}))])
    patch_cell(nb, PC_OURS_MANIFEST_AT, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + OWN_GL_MANIFEST_ADD)])
    return OWN_GL_NOTE


def _call_name(f) -> str:
    return f.id if isinstance(f, ast.Name) else f"{_call_name(f.value)}.{f.attr}" if isinstance(f, ast.Attribute) else ""


def check_own_gl(nb: dict) -> None:
    """--own-gl по AST (строковые литералы — встроенные исходники N1, докстринги — не код и не проверяются): обёртка
    casmi26-glacier не подключается — нет import gl_fuse / gl_runner, sys.path.append/insert(GL_PKG), find/glob по
    casmi26-glacier (чекпойнт — ровно один поиск OWN_CKPT_GLOB); gl_fuse присваивается только в OWN-GL и ровно раз.
    Иначе ValueError."""
    bad, own, ck = [], 0, 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        for n in ast.walk(ast.parse("".join(c["source"]))):
            if isinstance(n, ast.Import) and any(a.name.split(".")[0] in ("gl_fuse", "gl_runner") for a in n.names):
                bad.append(f"import {[a.name for a in n.names]}")
            elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in ("gl_fuse", "gl_runner"):
                bad.append(f"from {n.module} import")
            elif isinstance(n, ast.Call):
                name = _call_name(n.func)
                if name in ("sys.path.append", "sys.path.insert") and any(
                        isinstance(a, ast.Name) and a.id == "GL_PKG" for a in n.args):
                    bad.append(f"{name}(GL_PKG)")
                if name.split(".")[-1] in ("find", "glob", "find_all", "iglob"):
                    lits = [a.value for a in ast.walk(n) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    bad += [f"{name}({v!r})" for v in lits if "casmi26-glacier" in v]
                    ck += lits.count(OWN_CKPT_GLOB)
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "gl_fuse" for t in n.targets):
                own += 1
    if own != 1:
        bad.append(f"gl_fuse присваивается {own} раз (нужно 1: OWN-GL)")
    if ck != 1:
        bad.append(f"чекпойнт {OWN_CKPT_GLOB} ищется {ck} раз (нужно 1)")
    if bad:
        raise ValueError(f"--own-gl: обёртка casmi26-glacier всё ещё подключена: {bad}")


# --own-ice (WP11 / SIM-4, docs/icr-design.md §1.3, §1.4, §4): ICEBERG на своём раннере kratosyan/casmi-icr (MIT,
# clean-room по docs/icr-spec.md) вместо обёртки casmi26-iceberg (ice_runner.py / fuse.py / shim, лицензия не объявлена);
# чекпойнты gen / inten — наш экспорт официальных ms-pred MassSpecGym msg_all (выход кернела <user>/casmi-iceberg-ckpt,
# scripts/prepare_kaggle_iceckpt.py; sha256 сверяет раннер), колёса site — выход кернела <user>/casmi-sim-wheels
# (scripts/prepare_kaggle_simwheels.py: пять колёс PyPI под пинами, суффикс .ice); casmi26-iceberg не подключается.
# Требует --own-gl (якорь run_manifest — строка OWN-GL; GLACIER и N1 берут колёса из ICE_PKG/wheels). Пины — из
# закоммиченных снимков scripts/icr_release.json (prepare_kaggle_icr.py dataset --release) и
# scripts/simwheels_release.json (prepare_kaggle_simwheels.py --release), не из src: ноутбук сверяет sha манифестов и
# всех файлов до run_ice. Вариант B (--ice-wheels iceberg, без PyPI): casmi26-iceberg подключён только ради пяти колёс
# wheels/*.whl.ice (sha256 — пины дизайна §1.2 = PINS prepare_kaggle_simwheels.py), его код не импортируется.
ICR_RELEASE = config.PROJECT_ROOT / "scripts" / "icr_release.json"
SIMWHEELS_RELEASE = config.PROJECT_ROOT / "scripts" / "simwheels_release.json"
AHMED_SHA_RELEASE = config.PROJECT_ROOT / "scripts" / "ahmed_sha.json"   # --pin-ahmed-sha (ниже)
OWN_ICE_DS = "casmi-icr"                                # датасет <user>/casmi-icr (prepare_kaggle_icr.py dataset)
OWN_ICE_MANIFEST_GLOB = "casmi-icr/**/icr_manifest.json"
OWN_ICE_RUNNER = "icr_runner.py"                        # копия фасада в ICE_PKG (= RUNNER src/casmi/icr/fuse.py)
OWN_ICE_CKPT_KERNEL = "casmi-iceberg-ckpt"
OWN_ICE_CKPT_GLOBS = ("casmi-iceberg-ckpt/**/ckpt/gen.pt", "casmi-iceberg-ckpt/**/ckpt/inten.pt")
OWN_ICE_WHEELS_KERNEL = "casmi-sim-wheels"
OWN_ICE_WHEELS_GLOB = "casmi-sim-wheels/**/simwheels_manifest.json"
OWN_ICE_B_GLOB = "casmi26-iceberg/**/wheels/rdkit-2025.3.6-*.whl.ice"   # вариант B: каталог колёс casmi26-iceberg
OWN_ICE_DROP = ["ahmedberatozer/casmi26-iceberg"]       # в варианте B не используется (датасет — ради колёс)
OWN_ICE_WHEELS = ("simwheels", "iceberg")               # --ice-wheels: A (по умолчанию) — кернел колёс, B — датасет
OWN_ICE_OLD = """    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    sys.path.append(ICE_PKG)
    import fuse as ice_fuse
"""
OWN_ICE_C8_OLD = "_simulator_pkg = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n"
OWN_ICE_NEW = """\
    # OWN-ICE (kratosyan, --own-ice): свой раннер ICEBERG kratosyan/casmi-icr (MIT; clean-room по поведенческой спецификации)
    # вместо обёртки casmi26-iceberg; чекпойнты gen / inten — наш экспорт официальных ms-pred MassSpecGym msg_all (кернел
    # kratosyan/casmi-iceberg-ckpt; sha256 сверяет раннер); колёса site — SIM_WHEELS_DIR (ячейка настройки). ICE_PKG и
    # симлинк wheels — до проверок: GLACIER и N1 берут колёса из ICE_PKG и при сбое ICE. Версия датасета и все его файлы
    # сверяются до run_ice: сбой -> ICE FAILED.
    import shutil as _icr_sh, importlib.util as _icr_iu
    ICE_PKG = '/tmp/icr_pkg'
    os.makedirs(os.path.join(ICE_PKG, 'ckpt'), exist_ok=True)
    if not os.path.lexists(os.path.join(ICE_PKG, 'wheels')):
        os.symlink(SIM_WHEELS_DIR, os.path.join(ICE_PKG, 'wheels'))
    ICR_MANIFEST_SHA256 = '__MANIFEST__'
    _icr_man = find('__ICR_GLOB__')
    assert sha256(_icr_man) == ICR_MANIFEST_SHA256, ('OWN-ICE: casmi-icr не той версии', _icr_man)
    ICR_DIR = os.path.dirname(_icr_man)
    for _icr_r, _icr_h in json.load(open(_icr_man))['files'].items():
        assert sha256(os.path.join(ICR_DIR, _icr_r)) == _icr_h['sha256'], ('OWN-ICE: файл casmi-icr', _icr_r)
    _icr_sh.copyfile(os.path.join(ICR_DIR, 'icr_facade.py'), os.path.join(ICE_PKG, 'icr_runner.py'))
    for _icr_s, _icr_d in ((os.path.join(ICR_DIR, 'icr'), os.path.join(ICE_PKG, 'icr')),
                           (find('__GEN__'), os.path.join(ICE_PKG, 'ckpt', 'gen.pt')),
                           (find('__INTEN__'), os.path.join(ICE_PKG, 'ckpt', 'inten.pt'))):
        if not os.path.lexists(_icr_d):
            os.symlink(_icr_s, _icr_d)
    _icr_spec = _icr_iu.spec_from_file_location('icr_fuse', os.path.join(ICR_DIR, 'icr', 'fuse.py'))
    ice_fuse = _icr_iu.module_from_spec(_icr_spec)
    sys.modules['icr_fuse'] = ice_fuse
    _icr_spec.loader.exec_module(ice_fuse)
    ICR_INFO = dict(kind='own', manifest_sha256=ICR_MANIFEST_SHA256,
                    facade_sha256=sha256(os.path.join(ICE_PKG, 'icr_runner.py')),
                    wheels_manifest_sha256=SIM_WHEELS_MANIFEST_SHA256)
    print('OWN-ICE casmi-icr', ICR_DIR, ICR_INFO, flush=True)
"""
OWN_ICE_C8_NEW = {"simwheels": """\
# OWN-ICE (kratosyan, --own-ice): колёса site симулятора — выход нашего кернела kratosyan/casmi-sim-wheels (пять колёс
# PyPI под пинами, суффикс .ice) вместо wheels/ датасета casmi26-iceberg (он не подключён). Версия манифеста и все его
# файлы сверяются здесь, вне try: сбой громкий. _simulator_pkg — каталог с wheels/ (simulator_rdkit_wheel ниже).
SIM_WHEELS_MANIFEST_SHA256 = '__WHEELS__'
_simwheels_man = find('__WHEELS_GLOB__')
assert sha256(_simwheels_man) == SIM_WHEELS_MANIFEST_SHA256, ('OWN-ICE: casmi-sim-wheels не той версии', _simwheels_man)
_simulator_pkg = os.path.dirname(_simwheels_man)
for _sw_r, _sw_h in json.load(open(_simwheels_man))['files'].items():
    assert sha256(os.path.join(_simulator_pkg, _sw_r)) == _sw_h['sha256'], ('OWN-ICE: файл casmi-sim-wheels', _sw_r)
SIM_WHEELS_DIR = os.path.join(_simulator_pkg, 'wheels')
""", "iceberg": """\
# OWN-ICE (kratosyan, --own-ice --ice-wheels iceberg; вариант B без PyPI): колёса site симулятора — каталог wheels/
# датасета casmi26-iceberg: он подключён только ради этих пяти сторонних колёс (sha256 запинены ниже), его код не
# импортируется и не запускается. Сверка — здесь, вне try: сбой громкий.
SIM_WHEELS_MANIFEST_SHA256 = None
SIM_WHEELS_PINS = {
__PINS__}
SIM_WHEELS_DIR = os.path.dirname(find('__B_GLOB__'))
_simulator_pkg = os.path.dirname(SIM_WHEELS_DIR)
for _sw_r, _sw_h in SIM_WHEELS_PINS.items():
    assert sha256(os.path.join(SIM_WHEELS_DIR, _sw_r)) == _sw_h, ('OWN-ICE: колесо casmi26-iceberg', _sw_r)
# site ставит ВСЕ колёса wheels/ (_claw_preseed_site, раннеры): датасет смонтирован без версии — лишнее колесо новой
# версии встало бы без пина. Поэтому в wheels/ ровно запиненные файлы
_sw_found = sorted(os.path.basename(_p) for _p in glob.glob(os.path.join(SIM_WHEELS_DIR, '*.whl*')))
assert _sw_found == sorted(SIM_WHEELS_PINS), ('OWN-ICE: в wheels/ casmi26-iceberg не ровно запиненные колёса', _sw_found)
"""}
OWN_ICE_MANIFEST_ADD = ("               ice_runner=(dict(ICR_INFO, loads=ice_fuse.loads_audit(ICE_PKG)) "
                        "if 'ICR_INFO' in globals() else None),   # OWN-ICE (kratosyan)\n")
_OWN_ICE_SITE = {   # колёса site в атрибуции: вариант A — PyPI через наш кернел, B — файлы casmi26-iceberg
    "simwheels": """
  The simulator's site wheels are rdkit 2025.3.6 (BSD-3-Clause), pytorch_lightning 2.6.6, torchmetrics 1.9.0 and
  lightning_utilities 0.15.3 (Apache-2.0) and einops 0.8.2 (MIT), taken from PyPI by our kernel `casmi-sim-wheels`
  (sha256-pinned, files byte-identical to PyPI). `casmi26-iceberg` and `casmi26-glacier` are not attached.
""",
    "iceberg": """
  The simulator's site wheels are rdkit 2025.3.6 (BSD-3-Clause), pytorch_lightning 2.6.6, torchmetrics 1.9.0 and
  lightning_utilities 0.15.3 (Apache-2.0) and einops 0.8.2 (MIT): the five wheel files of `casmi26-iceberg`, which is
  attached only for them (sha256-pinned to the PyPI files; none of its code is imported or run). `casmi26-glacier` is
  not attached.
"""}
OWN_ICE_ATTR = {w: (OWN_GL_ATTR[1], """ICEBERG and GLACIER run on our own
  runners `casmi-icr` and `casmi-glr` (MIT: clean-room implementations of the wrapper interfaces from behavioural
  specifications; spectral kernels copied from ahmedberatozer's MIT `casmi` package; vendored ms-pred, and LinSATNet for
  GLACIER, MIT). Their checkpoints are our own exports of the official ms-pred checkpoints (downloaded from the ms-pred
  README links, sha256-pinned, tensors unchanged): ICEBERG MassSpecGym msg_all gen/inten (kernel `casmi-iceberg-ckpt`)
  and GLACIER `GLACIER_checkpoint/best.ckpt` (kernel `casmi-glacier-ckpt`).""" + site)
                for w, site in _OWN_ICE_SITE.items()}
OWN_ICE_ATTR_CKPT = ("""The
  checkpoints in `casmi26-iceberg` / `casmi26-glacier` are presented by ahmedberatozer as the ms-pred MassSpecGym models;
  their tensor equality with the official ms-pred checkpoints is being verified (originals: Dropbox shares from the
""", """The
  checkpoints used here are our own exports of the official ms-pred checkpoints (kernels `casmi-iceberg-ckpt` and
  `casmi-glacier-ckpt`, tensors unchanged; originals: Dropbox shares from the
""")
OWN_ICE_NOTE = {w: ("ICEBERG runs on our own runner kratosyan/casmi-icr (MIT; clean-room implementation of the "
                    "casmi26-iceberg wrapper interface, dataset version and files sha256-checked before the run) with "
                    "our own export of the official ms-pred MassSpecGym msg_all checkpoints (kernel "
                    "kratosyan/casmi-iceberg-ckpt) " + tail) for w, tail in (
    ("simwheels", "and the simulator site wheels from PyPI (kernel kratosyan/casmi-sim-wheels, sha256-pinned); "
                  "casmi26-iceberg is not attached"),
    ("iceberg", "and the simulator site wheels of casmi26-iceberg (attached only for these five third-party wheels, "
                "sha256-pinned; none of its code is used)"))}


def icr_release() -> dict:
    """Снимок выпущенной версии casmi-icr (scripts/icr_release.json): sha манифеста и фасада."""
    if not ICR_RELEASE.is_file():
        raise ValueError(f"--own-ice: нет {ICR_RELEASE} (scripts/prepare_kaggle_icr.py dataset --user … --release)")
    rel = json.loads(ICR_RELEASE.read_text())
    for k in ("manifest_sha256", "facade_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(rel.get(k, ""))):
            raise ValueError(f"--own-ice: {ICR_RELEASE}: {k} не sha256")
    return rel


def ice_wheel_pins() -> dict[str, str]:
    """Пины пяти колёс site (дизайн §1.2 = PINS prepare_kaggle_simwheels.py): {<имя>.whl.ice: sha256}."""
    from prepare_kaggle_simwheels import PINS, SUFFIX
    return {f"{f}{SUFFIX}": h for _p, _v, f, h in PINS}


def simwheels_release() -> dict:
    """Снимок выхода кернела casmi-sim-wheels (scripts/simwheels_release.json): sha манифеста и файлов; колёса в нём —
    ровно пять пинов ice_wheel_pins()."""
    if not SIMWHEELS_RELEASE.is_file():
        raise ValueError(f"--own-ice: нет {SIMWHEELS_RELEASE} (python scripts/prepare_kaggle_simwheels.py --release …)")
    rel = json.loads(SIMWHEELS_RELEASE.read_text())
    files = rel.get("files")
    if not re.fullmatch(r"[0-9a-f]{64}", str(rel.get("manifest_sha256", ""))) or not isinstance(files, dict) or not all(
            re.fullmatch(r"[0-9a-f]{64}", str(h)) for h in files.values()):
        raise ValueError(f"--own-ice: {SIMWHEELS_RELEASE}: manifest_sha256 / files — не sha256")
    whl = {r[len("wheels/"):]: h for r, h in files.items() if r.startswith("wheels/")}
    if whl != ice_wheel_pins():
        raise ValueError(f"--own-ice: {SIMWHEELS_RELEASE}: колёса не равны пинам §1.2: {sorted(whl)}")
    return rel


def own_ice_c8(wheels: str) -> str:
    """Блок ячейки настройки вместо OWN_ICE_C8_OLD: SIM_WHEELS_DIR, _simulator_pkg, SIM_WHEELS_MANIFEST_SHA256."""
    if wheels == "simwheels":
        return fill(OWN_ICE_C8_NEW[wheels], {"__WHEELS__": simwheels_release()["manifest_sha256"],
                                             "__WHEELS_GLOB__": OWN_ICE_WHEELS_GLOB})
    pins = "".join(f"    {f!r}: {h!r},\n" for f, h in ice_wheel_pins().items())
    return fill(OWN_ICE_C8_NEW[wheels], {"__B_GLOB__": OWN_ICE_B_GLOB, "__PINS__": pins})


def own_ice_new() -> str:
    """Блок try ICE вместо OWN_ICE_OLD с пинами снимка casmi-icr."""
    return fill(OWN_ICE_NEW, {"__MANIFEST__": icr_release()["manifest_sha256"], "__ICR_GLOB__": OWN_ICE_MANIFEST_GLOB,
                              "__GEN__": OWN_ICE_CKPT_GLOBS[0], "__INTEN__": OWN_ICE_CKPT_GLOBS[1]})


def patch_own_ice(nb: dict, args) -> str:
    """--own-ice: три строки подключения обёртки в try ICE (яч. ICE/GLACIER) → OWN_ICE_NEW с пинами снимка casmi-icr;
    строка _simulator_pkg ячейки настройки → own_ice_c8 (колёса site); run_manifest.ice_runner — после строки OWN-GL.
    Тексты атрибуции — в build. Вызывается после patch_own_gl. → заметка первой ячейки."""
    patch_cell(nb, OWN_ICE_OLD, [(OWN_ICE_OLD, own_ice_new())])
    patch_cell(nb, OWN_ICE_C8_OLD, [(OWN_ICE_C8_OLD, own_ice_c8(args.ice_wheels))])
    patch_cell(nb, OWN_GL_MANIFEST_ADD, [(OWN_GL_MANIFEST_ADD, OWN_GL_MANIFEST_ADD + OWN_ICE_MANIFEST_ADD)])
    return OWN_ICE_NOTE[args.ice_wheels]


def _bound_names(n: ast.AST) -> list[str]:
    """Имена, которые узел связывает: Name в контексте Store и импорт (as-имя или первый компонент)."""
    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
        return [n.id]
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        return [a.asname or a.name.split(".")[0] for a in n.names]
    return []


def check_own_ice(nb: dict, meta: dict, wheels: str = "simwheels") -> None:
    """--own-ice по AST (строковые литералы — встроенные исходники N1 и прочих, докстринги — не код и не проверяются) и
    по метаданным; wheels — вариант колёс (--ice-wheels). Обёртка casmi26-iceberg не подключается: нет import fuse /
    ice_runner (и from …), sys.path.append/insert(ICE_PKG), литералов с casmi26-iceberg в find/glob/find_all/iglob (в
    варианте B — ровно один поиск OWN_ICE_B_GLOB, каталог колёс). ice_fuse и _simulator_pkg связываются ровно по разу;
    глобы чекпойнтов gen / inten и колёс (A — OWN_ICE_WHEELS_GLOB, B — OWN_ICE_B_GLOB) и манифеста casmi-icr ищутся ровно
    по разу; ICE_PKG присваивается ровно раз, и он и симлинк wheels (os.symlink(SIM_WHEELS_DIR, …)) — раньше поиска
    манифеста casmi-icr (порядок — ячейка, строка, столбец). Метаданные: casmi26-iceberg не в dataset_sources (в варианте
    B — обязан быть), <user>/casmi-icr — в dataset_sources, <user>/casmi-iceberg-ckpt и (вариант A) <user>/casmi-sim-wheels
    — в kernel_sources. Иначе ValueError."""
    if wheels not in OWN_ICE_WHEELS:
        raise ValueError(f"--own-ice: вариант колёс {wheels!r} не из {OWN_ICE_WHEELS}")
    wglob = OWN_ICE_WHEELS_GLOB if wheels == "simwheels" else OWN_ICE_B_GLOB
    globs = {g: 0 for g in OWN_ICE_CKPT_GLOBS + (wglob, OWN_ICE_MANIFEST_GLOB)}
    bad, bound, at = [], {"ice_fuse": 0, "_simulator_pkg": 0}, {"ICE_PKG": [], "wheels": [], "manifest": []}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        for n in ast.walk(ast.parse("".join(c["source"]))):
            pos = (i, getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
            if isinstance(n, ast.Import) and any(a.name.split(".")[0] in ("fuse", "ice_runner") for a in n.names):
                bad.append(f"import {[a.name for a in n.names]}")
            elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in ("fuse", "ice_runner"):
                bad.append(f"from {n.module} import")
            elif isinstance(n, ast.Call):
                name = _call_name(n.func)
                if name in ("sys.path.append", "sys.path.insert") and any(
                        isinstance(a, ast.Name) and a.id == "ICE_PKG" for a in n.args):
                    bad.append(f"{name}(ICE_PKG)")
                if (name == "os.symlink" and n.args and isinstance(n.args[0], ast.Name)
                        and n.args[0].id == "SIM_WHEELS_DIR"):
                    at["wheels"].append(pos)
                if name.split(".")[-1] in ("find", "glob", "find_all", "iglob"):
                    lits = [a.value for a in ast.walk(n) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    bad += [f"{name}({v!r})" for v in lits
                            if "casmi26-iceberg" in v and not (wheels == "iceberg" and v == OWN_ICE_B_GLOB)]
                    for v in lits:
                        if v in globs:
                            globs[v] += 1
                    if OWN_ICE_MANIFEST_GLOB in lits:
                        at["manifest"].append(pos)
            for x in _bound_names(n):
                if x in bound:
                    bound[x] += 1
                if x == "ICE_PKG":
                    at["ICE_PKG"].append(pos)
    bad += [f"{x} связывается {k} раз (нужно 1: OWN-ICE)" for x, k in bound.items() if k != 1]
    bad += [f"{g} ищется {k} раз (нужно 1)" for g, k in globs.items() if k != 1]
    if len(at["ICE_PKG"]) != 1:
        bad.append(f"ICE_PKG присваивается {len(at['ICE_PKG'])} раз (нужно 1: OWN-ICE)")
    first = min(at["manifest"], default=None)
    for what in ("ICE_PKG", "wheels"):
        if first is None or not at[what] or min(at[what]) > first:
            bad.append(f"{what} не раньше проверки манифеста casmi-icr ({min(at[what], default=None)} / {first})")
    user = meta["id"].split("/")[0]
    ds, ks = meta["dataset_sources"], meta["kernel_sources"]
    if wheels == "simwheels" and set(OWN_ICE_DROP) & set(ds):
        bad.append(f"{OWN_ICE_DROP} в dataset_sources")
    if wheels == "iceberg" and not set(OWN_ICE_DROP) <= set(ds):
        bad.append(f"вариант B: {OWN_ICE_DROP} нет в dataset_sources (колёса)")
    if f"{user}/{OWN_ICE_DS}" not in ds:
        bad.append(f"{user}/{OWN_ICE_DS} нет в dataset_sources")
    bad += [f"{user}/{k} нет в kernel_sources" for k in (OWN_ICE_CKPT_KERNEL,) + (
        (OWN_ICE_WHEELS_KERNEL,) if wheels == "simwheels" else ()) if f"{user}/{k}" not in ks]
    if bad:
        raise ValueError(f"--own-ice: обёртка casmi26-iceberg всё ещё подключена или раскладка не та: {bad}")


# --pin-ahmed-sha (WP11 T15, docs/icr-design.md §4.4; план c-линии §4: «assert sha на все файлы ahmed»; допуск весов —
# docs/compliance-2026-10-23.md §1): пять датасетов ahmedberatozer смонтированы без версий (а fpnet_full1 грузится
# глобом без sha), поэтому в ячейке настройки сразу после find / sha256 и до первого чтения их файлов (MANIFEST v4b,
# пути движков, пул, PubChem) каждый файл всех пяти датасетов сверяется с пинами: множество файлов, размер, sha256.
# Пины — литералом из закоммиченного снимка scripts/ahmed_sha.json (prepare_kaggle_ahmedsha.py release: выход нашего
# кернела <user>/casmi-ahmed-sha), не из src. Расхождение — RuntimeError (на непроверенных весах не продолжаем); на
# вычисления блок не влияет (новые имена — только AHMED_SHA_* / _ahmed_sha_*). Атрибуция ячейки 0: веса и данные ahmed —
# его кодом casmi26-training-code (MIT, 19.10), пробелы записей — по compliance §1 (fe_D / ranker_v4b — условно).
AHMED_SHA_MARK = "def sha256(path, n=1 << 22):\n"   # ячейка настройки (c8): find / sha256 до первого чтения входов
AHMED_SHA_AT = "    return h.hexdigest()\nPOP_LAM, POP_UNION = 0.25, 200"
AHMED_SHA_BLOCK = """\
# AHMED-SHA (kratosyan, --pin-ahmed-sha; docs/icr-design.md §4.4): датасеты ahmedberatozer смонтированы без версий, поэтому
# до первого чтения их файлов (ниже в этой ячейке и дальше) каждый файл всех пяти датасетов сверяется с пинами — снимком
# выхода нашего кернела __KERNEL__ v__VERSION__ (scripts/ahmed_sha.json): множество файлов (ни лишних, ни недостающих),
# размер и sha256 (чанками, sha256 выше). Любое расхождение — RuntimeError: на непроверенных весах не продолжаем. На
# вычисления не влияет. Корень датасета — /kaggle/input/datasets/<owner>/<slug> или /kaggle/input/<slug>; иначе поиск
# папок <slug>: сначала те, что лежат в папке <owner> (у dmitriigluzdov внутри есть своя casmi26-pubchem-tier), иначе
# самые мелкие (как find: кратчайший путь); корень должен быть ровно один.
AHMED_SHA_INPUT = '/kaggle/input'
AHMED_SHA_PINS_SHA256 = '__SOURCE__'   # sha256 ahmed_sha.json кернела __KERNEL__ v__VERSION__
AHMED_SHA_PINS = {   # {датасет: {файл от корня: (байт, sha256)}}
__PINS__}
def _ahmed_sha_roots(slug):
    owner, name = slug.split('/')
    for p in (os.path.join(AHMED_SHA_INPUT, 'datasets', owner, name), os.path.join(AHMED_SHA_INPUT, name)):
        if os.path.isdir(p):
            return [p]
    hits = {os.path.realpath(p) for p in glob.glob(os.path.join(AHMED_SHA_INPUT, '**', name), recursive=True)
            if os.path.isdir(p)}
    own = sorted(p for p in hits if os.path.basename(os.path.dirname(p)) == owner)
    if own or not hits:
        return own
    top = min(p.count(os.sep) for p in hits)
    return sorted(p for p in hits if p.count(os.sep) == top)
def _ahmed_sha_check(pins):
    t0, bad, n, nb = time.time(), [], 0, 0
    for slug, files in pins.items():
        roots = _ahmed_sha_roots(slug)
        if len(roots) != 1:
            bad.append(f'{slug}: {len(roots)} dataset roots {roots[:3]}')
            continue
        found = set()
        for dp, dn, fn in os.walk(roots[0]):
            found.update(os.path.relpath(os.path.join(dp, f), roots[0]) for f in fn)
        bad += [f'{slug}/{r}: not pinned' for r in sorted(found - set(files))]
        bad += [f'{slug}/{r}: missing' for r in sorted(set(files) - found)]
        for r in sorted(found & set(files)):
            p, (size, h) = os.path.join(roots[0], r), files[r]
            if os.path.getsize(p) != size:
                bad.append(f'{slug}/{r}: {os.path.getsize(p)} bytes, pinned {size}')
            elif sha256(p) != h:
                bad.append(f'{slug}/{r}: sha256 differs from the pin')
            else:
                n, nb = n + 1, nb + size
    if bad:
        raise RuntimeError(f'AHMED-SHA: {len(bad)} mismatch(es) with the pins of __KERNEL__: {bad[:8]}')
    print(f'AHMED-SHA OK: {n} files, {nb} bytes, {time.time() - t0:.1f} s (pins {AHMED_SHA_PINS_SHA256[:12]})', flush=True)
_ahmed_sha_check(AHMED_SHA_PINS)
"""
AHMED_SHA_NOTE = ("every file of ahmedberatozer's five datasets (casmi26-fpnet-full1, casmi26-pubchem-tier, "
                  "casmi26-v2-pool, casmi26-v3-models, casmi26-v4b-models; mounted without versions) is checked by size "
                  "and sha256 against pins from our kernel kratosyan/casmi-ahmed-sha before any of them is read; any "
                  "mismatch stops the notebook")
AHMED_SHA_ATTR = ("is MIT since 2026-10-13. ", """is MIT since 2026-10-13. His weights used here (FPNet A, B and full1,
  fe_D, ranker_v4b, fragnet stage A/B, prior tables) and his data `casmi26-v2-pool` and `casmi26-pubchem-tier` were
  produced by his public training code `ahmedberatozer/casmi26-training-code` (MIT, published 2026-10-19; the sha256 of
  the weight files match its README). Its records have gaps: no seeds recorded for FPNet B and full1 (the full1 command
  was reconstructed); the fe_D EMA re-wrapping was done by hand and its extraction script written afterwards; ranker_v4b
  has no training log; the ranker_v4b, fragnet and prior-table scripts were edited after the runs. We have not re-run
  that code. Every file of his five datasets attached here (`casmi26-fpnet-full1`, `casmi26-pubchem-tier`,
  `casmi26-v2-pool`, `casmi26-v3-models`, `casmi26-v4b-models`) is checked by size and sha256 against pins from our
  kernel `casmi-ahmed-sha` before use; the notebook stops on any mismatch.
  """)
AHMED_SHA_ATTR_FORBIDDEN = ("being verified", "COCONUT (CC BY")   # план c-линии §4: эти формулировки в c16i сведены


def ahmed_sha_release() -> dict:
    """Снимок scripts/ahmed_sha.json (prepare_kaggle_ahmedsha.load_release: ровно пять датасетов ahmed, sha256 / bytes)."""
    from prepare_kaggle_ahmedsha import load_release
    return load_release(AHMED_SHA_RELEASE)


def ahmed_sha_pins(rel: dict | None = None, v4b_own: bool = False) -> dict[str, dict[str, tuple[int, str]]]:
    """Пины ноутбука из снимка: {датасет: {файл: (байт, sha256)}} в порядке AHMED_SLUGS и имён файлов. v4b_own: без
    fe_D.pt и ranker_v4b.pkl casmi26-v4b-models (--v4b-own: они не открываются, V4B_OWN_UNREAD)."""
    from prepare_kaggle_ahmedsha import AHMED_SLUGS
    rel = rel or ahmed_sha_release()
    return {s: {r: (v["bytes"], v["sha256"]) for r, v in sorted(rel["datasets"][s]["files"].items())
                if not (v4b_own and s == V4B_OWN_DS and r in V4B_OWN_UNREAD)}
            for s in AHMED_SLUGS}


def ahmed_sha_block(rel: dict | None = None, v4b_own: bool = False) -> str:
    """Блок AHMED-SHA ячейки настройки с пинами снимка (литерал). v4b_own (--v4b-own): пины без двух файлов V4B,
    AHMED_SHA_UNREAD после литерала, строка «not pinned» их не считает."""
    rel = rel or ahmed_sha_release()
    pins = "".join(f"    {s!r}: {{\n" + "".join(f"        {r!r}: ({b}, {h!r}),\n" for r, (b, h) in files.items())
                   + "    },\n" for s, files in ahmed_sha_pins(rel, v4b_own).items())
    blk = AHMED_SHA_BLOCK
    if v4b_own:
        blk = _subst(blk, [("__PINS__}\n", "__PINS__}\n" + V4B_OWN_UNREAD_LINE.replace(
            "__UNREAD__", repr({V4B_OWN_DS: V4B_OWN_UNREAD}))), V4B_OWN_NOTPINNED])
    return fill(blk, {"__SOURCE__": rel["source_sha256"], "__PINS__": pins}).replace(
        "__KERNEL__", rel["kernel"]).replace("__VERSION__", str(rel["kernel_version"]))


def patch_pin_ahmed_sha(nb: dict, v4b_own: str | None = None) -> str:
    """--pin-ahmed-sha: блок AHMED-SHA в ячейку настройки сразу после def sha256 (до POP_LAM и первого find по входам).
    v4b_own (пользователь, --v4b-own): перед блоком — сторож V4B-OWN, пины без fe_D.pt / ranker_v4b.pkl.
    Тексты атрибуции — в build. → заметка первой ячейки."""
    head = v4b_own_guard(v4b_own) if v4b_own else ""
    patch_cell(nb, AHMED_SHA_MARK, [(AHMED_SHA_AT, AHMED_SHA_AT.replace(
        "POP_LAM", head + ahmed_sha_block(v4b_own=bool(v4b_own)) + "POP_LAM", 1))])
    return AHMED_SHA_NOTE


def _ahmed_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Имена, по которым ноутбук находит файлы ahmed. → (подстроки: имена датасетов и базовые имена всех файлов, кроме
    исходников .py — веса и ресурсы под code/ (fragnet stageA / B, prior_tables …) тоже; базовые имена всех файлов —
    для масок)."""
    from prepare_kaggle_ahmedsha import AHMED_SLUGS
    names, base = {s.split("/")[1] for s in AHMED_SLUGS}, set()
    for files in ahmed_sha_pins().values():
        base |= {r.rsplit("/", 1)[-1] for r in files}
    names |= {b for b in base if not b.endswith(".py")}
    return tuple(sorted(names)), tuple(sorted(base))


def _ahmed_lit_hit(v: str, names: tuple[str, ...], base: tuple[str, ...]) -> bool:
    """Строковый литерал v указывает на файл ahmed: содержит имя датасета / файла (_ahmed_names) или его последняя
    компонента — маска glob (* ? [) не из одних звёздочек / точек, подходящая к базовому имени файла ahmed
    ('fpnet_full1*.pt', '*.pkl'). Голые '**' / '*' (каталоги, как в def find) — не чтение."""
    import fnmatch                            # локально (до T14 импорт наверху сдвигал GL_COVERED_CELL)
    if any(x in v for x in names):
        return True
    last = v.rsplit("/", 1)[-1]
    return (any(ch in last for ch in "*?[") and not set(last) <= set("*?.")
            and any(fnmatch.fnmatchcase(b, last) for b in base))


def check_pin_ahmed_sha(nb: dict, meta: dict, fixes: tuple = ()) -> None:
    """--pin-ahmed-sha по AST и метаданным: AHMED_SHA_PINS присваивается ровно раз, его литерал = пинам снимка
    scripts/ahmed_sha.json, AHMED_SHA_PINS_SHA256 = source_sha256 снимка; _ahmed_sha_check определяется и вызывается
    (с AHMED_SHA_PINS, на верхнем уровне) ровно по разу, в ячейке с def sha256 и после неё; вызов — раньше любого вызова,
    в строковых литералах которого есть имя датасета или файла ahmed (кроме .py) или маска glob к его файлу
    (_ahmed_lit_hit; порядок — ячейка, строка, столбец). Метаданные: все пять датасетов ahmed — в dataset_sources (иначе блок упадёт на Kaggle). Ячейка 0:
    атрибуция AHMED_SHA_ATTR на месте, формулировок AHMED_SHA_ATTR_FORBIDDEN нет. Иначе ValueError."""
    from prepare_kaggle_ahmedsha import AHMED_SLUGS
    rel = ahmed_sha_release()
    # --v4b-own: пины без fe_D.pt / ranker_v4b.pkl допустимы только вместе со сторожем V4B-OWN (AHMED_SHA_UNREAD и
    # sys.addaudithook(_v4b_own_guard) в той же ячейке; полностью сторож проверяет check_v4b_own)
    texts = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    v4b_own = any("AHMED_SHA_UNREAD = " in t for t in texts)
    if v4b_own and not any("AHMED_SHA_UNREAD = " in t and "sys.addaudithook(_v4b_own_guard)" in t for t in texts):
        raise ValueError("--pin-ahmed-sha: AHMED_SHA_UNREAD без сторожа V4B-OWN в ячейке настройки")
    want = ahmed_sha_pins(rel, v4b_own)
    names, base = _ahmed_names()
    bad, at = [], {"pins": [], "src": [], "def": [], "call": [], "sha256": [], "read": []}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        tree = ast.parse("".join(c["source"]))
        for n in ast.walk(tree):
            pos = (i, getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AHMED_SHA_PINS" for t in n.targets):
                at["pins"].append(pos)
                try:
                    if ast.literal_eval(n.value) != want:
                        bad.append("литерал AHMED_SHA_PINS ≠ scripts/ahmed_sha.json")
                except ValueError:
                    bad.append("AHMED_SHA_PINS — не литерал")
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AHMED_SHA_PINS_SHA256"
                                                   for t in n.targets):
                at["src"].append(pos)
                if not (isinstance(n.value, ast.Constant) and n.value.value == rel["source_sha256"]):
                    bad.append("AHMED_SHA_PINS_SHA256 ≠ source_sha256 снимка")
            elif isinstance(n, ast.FunctionDef) and n.name in ("_ahmed_sha_check", "sha256"):
                at["def" if n.name == "_ahmed_sha_check" else "sha256"].append(pos)
            elif isinstance(n, ast.Call):
                if _call_name(n.func) == "_ahmed_sha_check":
                    at["call"].append(pos)
                    if not (len(n.args) == 1 and not n.keywords and isinstance(n.args[0], ast.Name)
                            and n.args[0].id == "AHMED_SHA_PINS"
                            and any(isinstance(e, ast.Expr) and e.value is n for e in tree.body)):
                        bad.append("_ahmed_sha_check вызывается не так: нужно _ahmed_sha_check(AHMED_SHA_PINS) на "
                                   "верхнем уровне ячейки")
                lits = [a.value for a in ast.walk(n) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if any(_ahmed_lit_hit(v, names, base) for v in lits):
                    at["read"].append(pos)
    for k, what in (("pins", "AHMED_SHA_PINS присваивается"), ("src", "AHMED_SHA_PINS_SHA256 присваивается"),
                    ("def", "_ahmed_sha_check определяется"), ("call", "_ahmed_sha_check вызывается")):
        if len(at[k]) != 1:
            bad.append(f"{what} {len(at[k])} раз (нужно 1)")
    if len(at["call"]) == 1:
        call = at["call"][0]
        if not any(p[0] == call[0] and p < call for p in at["sha256"]):
            bad.append("_ahmed_sha_check не после def sha256 своей ячейки")
        if at["def"] and min(at["def"]) > call:
            bad.append("_ahmed_sha_check вызывается до определения")
        first = min(at["read"], default=None)
        if first is not None and first < call:
            bad.append(f"файлы ahmed ищутся раньше сверки: {first} < {call}")
    miss = [s for s in AHMED_SLUGS if s not in meta["dataset_sources"]]
    if miss:
        bad.append(f"датасетов ahmed нет в dataset_sources: {miss}")
    head = "".join(nb["cells"][0]["source"]) if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown" else ""
    if not v4b_own and _fixed(AHMED_SHA_ATTR[1], fixes) not in head:
        bad.append("в ячейке 0 нет атрибуции AHMED-SHA (casmi26-training-code, пины)")
    if v4b_own and not ("His fe_D, ranker_v4b and family resources (fragnet stage" in head
                        and "kernel `casmi-ahmed-sha` before use, except `fe_D.pt` and" in head):
        bad.append("в ячейке 0 нет атрибуции AHMED-SHA варианта --v4b-own")
    bad += [f"в ячейке 0 осталось {x!r}" for x in AHMED_SHA_ATTR_FORBIDDEN if x in head]
    if bad:
        raise ValueError(f"--pin-ahmed-sha: {bad}")


# --e1-det (E1-DET, kratosyan): Engine 1 (casmi.engine ahmedberatozer, MIT; casmi26-v4b-models code/casmi/engine.py,
# sha256 d914bf9d…, ≈стр. 356) выбирает аддукт объединённого спектра полярности как max(set(adducts), key=adducts.count).
# При равенстве счётчиков (видимый тест: 4 молекулы из 400, в смоуке m_068354 — [M-H]- ×2 и [M+CH2O2-H]- ×2) победитель
# зависит от порядка обхода множества строк, то есть от хеш-сида процесса ядра: PYTHONHASHSEED=0 (ячейка ROBUST) действует
# только на подпроцессы. Отсюда два состояния списка E1 между коммитами. В ячейке Engine 1 сразу после импорта
# casmi.engine (до первого использования Engine) модуль пересобирается в памяти из своего файла с одной заменой — первый
# максимум в порядке строк (как в PubChem-канале E006, probe_core2: max(adducts, key=adducts.count)); файлы датасета не
# меняются (пины AHMED-SHA те же), имена импорта ячейки импортируются заново. Подпроцессы E1 не вызывают: PubChem-канал —
# своя копия ветки M с первым максимумом, наш движок / OURS / Engine 2 — не casmi.engine; V1FE (fe_v4/v1engine) берёт
# аддукт для своих видов сам (merged_adduct: частота в train, затем алфавит — детерминирован) и FEATURES из
# пересобранного модуля.
# Правило «первый максимум» выбрано намеренно: оно совпадает с PubChem-каналом и с --robust (fix_adduct_ties), но НЕ с
# fe_v4 (merged_adduct; на видимом тесте расходится у m_517c87: E1 — [M+NH4]+, fe_v4 — [M+H]+) и не с обучением FPNet
# (traindata.item: аддукт случайного якоря среди спектров той же полярности; window_mrr — первая строка). Обучение ранкера
# v4b шло на симуляциях со случайным хеш-сидом, так что ни одно правило не воспроизводит обучение; цель — только
# воспроизводимость между сессиями.
# --e1-det требует --pin-ahmed-sha: блок сверяет sha256 файла, из которого пересобирается casmi.engine (__file__), с пином
# AHMED_SHA_PINS (ячейка настройки) — патч применяется только к закреплённому engine.py.
E1DET_IMPORT = "from casmi.engine import Engine, EngineCfg, FEATURES\n"
E1DET_OLD = "ad = max(set(adducts), key=adducts.count)"
E1DET_NEW = "ad = max(adducts, key=adducts.count)"
E1DET_LOG = "E1-DET: adduct tie-break = first max in row order (casmi.engine patched in memory; file sha "
E1DET_PIN = ("ahmedberatozer/casmi26-v4b-models", "code/casmi/engine.py")   # ключ пина engine.py в AHMED_SHA_PINS
E1DET_BLOCK = """# E1-DET (kratosyan): аддукт объединённого спектра Engine 1 без зависимости от хеш-сида процесса ядра (PYTHONHASHSEED=0
# действует только на подпроцессы). Модуль casmi.engine пересобирается в памяти из своего файла с одной заменой —
# выбор через множество set(adducts) -> первый максимум в порядке строк (как в PubChem-канале). Файл не меняется;
# имена ниже импортируются из пересобранного модуля заново. Литерал _E1D_OLD записан двумя частями: правка --robust
# (fix_adduct_ties) переписывает эту строку во всём встроенном коде. sha256 файла сверяется с пином AHMED_SHA_PINS
# (ячейка настройки): пересобирается только закреплённый engine.py.
import hashlib as _e1d_hashlib
import casmi.engine as _e1d_mod
_E1D_OLD = __OLD__
_E1D_NEW = __NEW__
with open(_e1d_mod.__file__, 'rb') as _e1d_f:
    _e1d_raw = _e1d_f.read()
_e1d_sha = _e1d_hashlib.sha256(_e1d_raw).hexdigest()
assert _e1d_sha == AHMED_SHA_PINS[__PIN__][1], ('E1-DET: casmi.engine is not the pinned file', _e1d_mod.__file__, _e1d_sha)
_e1d_src = _e1d_raw.decode('utf-8')
assert _e1d_src.count(_E1D_OLD) == 1, ('E1-DET: tie-break line count in casmi.engine', _e1d_src.count(_E1D_OLD))
exec(compile(_e1d_src.replace(_E1D_OLD, _E1D_NEW), _e1d_mod.__file__, 'exec'), _e1d_mod.__dict__)
__IMPORT__assert __SAME__
print(f'__LOG__{_e1d_sha[:12]})', flush=True)
"""
E1DET_NOTE = ("Engine 1 merged-view adduct tie-break made deterministic: casmi.engine is re-executed in memory with "
              "`max(adducts, key=adducts.count)` (first maximum in row order, as in the PubChem channel) instead of "
              "`max(set(adducts), key=adducts.count)`, whose ties followed the kernel's random hash seed; the dataset "
              "file is unchanged")


E1DET_LIT_RE = re.compile(r"\bfrom\s+casmi\.engine\s+import\b|\bimport\s+casmi\.engine\b"
                          r"|\bfrom\s+casmi\s+import\b[^\n]*\bengine\b|\b(?:import_module|__import__)\(\s*['\"]casmi\.engine"
                          r"|\bcasmi\.engine\.\w")   # литералы (исходники подпроцессов), подключающие casmi.engine


def _e1det_names(line: str = E1DET_IMPORT) -> list[str]:
    """Имена строки импорта casmi.engine (без псевдонимов)."""
    node = ast.parse(line).body[0]
    assert isinstance(node, ast.ImportFrom) and node.module == "casmi.engine" and node.level == 0, line
    assert all(a.asname is None for a in node.names), line
    return [a.name for a in node.names]


def e1det_block(line: str = E1DET_IMPORT) -> str:
    """Блок E1-DET для вставки сразу после строки импорта line: пересборка casmi.engine, повторный импорт тех же имён,
    проверка, что они из пересобранного модуля, строка лога."""
    names = _e1det_names(line)
    head, tail = E1DET_OLD.split(" key=")              # 'ad = max(set(adducts),' ' key=adducts.count)': один литерал
    old = f"{head!r} {(' key=' + tail)!r}"                # для ast, но не шаблон ADDUCT_TIE_RE в тексте ячейки
    assert ast.literal_eval(old) == E1DET_OLD and not ADDUCT_TIE_RE.search(old)
    pin = f"{E1DET_PIN[0]!r}][{E1DET_PIN[1]!r}"
    return fill(E1DET_BLOCK, {"__OLD__": old, "__NEW__": repr(E1DET_NEW), "__IMPORT__": line, "__PIN__": pin,
                              "__SAME__": " and ".join(f"{n} is _e1d_mod.{n}" for n in names), "__LOG__": E1DET_LOG})


def patch_e1_det(nb: dict) -> str:
    """--e1-det: блок E1-DET в ячейку Engine 1 сразу после строки E1DET_IMPORT (до создания Engine). → заметка."""
    patch_cell(nb, E1DET_IMPORT, [(E1DET_IMPORT, E1DET_IMPORT + e1det_block())])
    return E1DET_NOTE


def check_e1_det(nb: dict) -> None:
    """--e1-det по AST всех ячеек (позиция — ячейка, строка, столбец): блок e1det_block() — ровно в одной ячейке, ровно
    раз; _E1D_OLD / _E1D_NEW — литералы E1DET_OLD / E1DET_NEW (по разу); ровно один exec(compile(… .replace(_E1D_OLD,
    _E1D_NEW) …)), перед ним assert … .count(_E1D_OLD) == 1; импортов из casmi.engine ровно два с одними именами — до exec
    и после; import casmi.engine — один, до exec; первое использование (чтение) этих имён — после повторного импорта;
    print со строкой лога E1DET_LOG — один, после exec; ни один строковый литерал (исходники подпроцессов) не импортирует
    casmi.engine и не содержит E1DET_OLD, кроме _E1D_OLD; в ячейке 0 — заметка E1DET_NOTE. Сверка sha256 файла модуля с
    AHMED_SHA_PINS[E1DET_PIN] — одна, до exec. Другие пути к casmi.engine (from casmi import engine, importlib.import_module /
    __import__('casmi.engine…'), атрибут casmi.engine) — нигде до повторного импорта; в строковых литералах — нигде
    (E1DET_LIT_RE). Иначе ValueError."""
    block, bad = e1det_block(), []
    if ADDUCT_TIE_RE.search(block):
        bad.append("блок E1-DET содержит шаблон ADDUCT_TIE_RE (--robust его перепишет)")
    texts = ["".join(c["source"]) for c in nb["cells"]]
    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and block in texts[i]]
    if len(hits) != 1 or texts[hits[0]].count(block) != 1:
        bad.append(f"блок E1-DET: ячеек {len(hits)}")
    names = set(_e1det_names())
    at = {"old": [], "new": [], "exec": [], "assert": [], "from": [], "import": [], "use": [], "log": [], "lit": [],
          "pin": [], "alt": []}
    pin_test = f"_e1d_sha == AHMED_SHA_PINS[{E1DET_PIN[0]!r}][{E1DET_PIN[1]!r}][1]"
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        for n in ast.walk(ast.parse(texts[i])):
            pos = (i, getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_E1D_OLD", "_E1D_NEW")
                                                 for t in n.targets):
                key = "old" if n.targets[0].id == "_E1D_OLD" else "new"
                at[key].append(pos)
                if not (isinstance(n.value, ast.Constant)
                        and n.value.value == (E1DET_OLD if key == "old" else E1DET_NEW)):
                    bad.append(f"_E1D_{key.upper()} — не литерал {E1DET_OLD if key == 'old' else E1DET_NEW!r}")
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "exec"
                  and ".replace(_E1D_OLD, _E1D_NEW)" in ast.unparse(n)):
                at["exec"].append(pos)
            elif (isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare)
                  and ast.unparse(n.test).endswith(".count(_E1D_OLD) == 1")):
                at["assert"].append(pos)
            elif isinstance(n, ast.Assert) and ast.unparse(n.test) == pin_test:
                at["pin"].append(pos)
            elif (isinstance(n, ast.ImportFrom) and n.module == "casmi" and n.level == 0
                  and any(a.name == "engine" for a in n.names)):
                at["alt"].append(pos)
            elif (isinstance(n, ast.Call) and _call_name(n.func).rsplit(".", 1)[-1] in ("import_module", "__import__")
                  and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("casmi.engine")
                          for a in n.args)):
                at["alt"].append(pos)
            elif (isinstance(n, ast.Attribute) and n.attr == "engine" and isinstance(n.value, ast.Name)
                  and n.value.id == "casmi"):
                at["alt"].append(pos)
            elif isinstance(n, ast.ImportFrom) and n.module == "casmi.engine":
                at["from"].append((pos, sorted(a.name for a in n.names)))
            elif isinstance(n, ast.Import) and any(a.name == "casmi.engine" for a in n.names):
                at["import"].append(pos)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names:
                at["use"].append(pos)
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
                  and E1DET_LOG in ast.unparse(n)):
                at["log"].append(pos)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                if E1DET_LIT_RE.search(n.value) or (E1DET_OLD in n.value and n.value != E1DET_OLD):
                    at["lit"].append(pos)
    for k in ("old", "new", "exec", "assert", "import", "log", "pin"):
        if len(at[k]) != 1:
            bad.append(f"{k}: {len(at[k])} (нужно 1)")
    if len(at["from"]) != 2 or at["from"][0][1] != at["from"][1][1] or set(at["from"][0][1]) != names:
        bad.append(f"импорты из casmi.engine: {at['from']}")
    if not bad:
        ex, re_imp = at["exec"][0], at["from"][1][0]
        if not (at["import"][0] < at["assert"][0] < ex and at["from"][0][0] < ex < re_imp and at["log"][0] > ex):
            bad.append(f"порядок: import {at['import']}, assert {at['assert']}, exec {ex}, from {at['from']}, "
                       f"log {at['log']}")
        if not at["old"][0] < at["assert"][0] or not at["new"][0] < ex:
            bad.append("литералы _E1D_OLD / _E1D_NEW — после использования")
        if not at["import"][0] < at["pin"][0] < ex:
            bad.append(f"сверка sha с пином — не между import casmi.engine и exec: {at['pin']}")
        if at["alt"] and min(at["alt"]) < re_imp:
            bad.append(f"casmi.engine подключается в обход блока до пересборки: {min(at['alt'])} < {re_imp}")
        if at["use"] and min(at["use"]) < re_imp:
            bad.append(f"имена casmi.engine используются до пересборки: {min(at['use'])} < {re_imp}")
        if not at["use"]:
            bad.append("имена casmi.engine не используются")
    if at["lit"]:
        bad.append(f"строковые литералы с импортом casmi.engine или строкой выбора аддукта: {at['lit'][:4]}")
    head = texts[0] if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown" else ""
    if E1DET_NOTE not in head:
        bad.append("в ячейке 0 нет заметки E1-DET")
    if E1DET_PIN[1] not in ahmed_sha_pins().get(E1DET_PIN[0], {}):
        bad.append(f"пина {E1DET_PIN} нет в scripts/ahmed_sha.json")
    if bad:
        raise ValueError(f"--e1-det: {bad}")


# --v4b-own (c12-R шаг 5, docs/c12r-runbook.md §3.10; kratosyan): Engine 1 ahmed без его fe_D (DreamsFP, вид D) и
# ranker_v4b — вместо них D' и R1, переобученные нами его же кодом (MIT) на тех же данных; ресурсы семейств (fragnet
# stage A / B, таблицы приоров) — пересобранные тем же кодом. Бандл — выход нашего кернела <user>/casmi-c12r-v4b (k9,
# out/v4b_own: fe_Dp.pt, ranker_R1.pkl, res/**, MANIFEST.json в формате V4B); код (casmi v1, fe_v4) и FPNet A / B
# остаются из casmi26-v4b-models под пинами AHMED-SHA. fe_D.pt и ranker_v4b.pkl ahmed не открываются:
#   (1) из AHMED_SHA_PINS они удалены, а AHMED-SHA не считает их «лишними» (AHMED_SHA_UNREAD) — и не хеширует;
#   (2) сторож sys.addaudithook на событие open (до AHMED-SHA и до первого чтения входов) не даёт открыть файл с таким
#       именем (по realpath), печатает «V4B-OWN GUARD armed» и копит нарушения (assert в ячейке Engine 1);
#   (3) ячейка настройки вместо MANIFEST V4B сверяет MANIFEST бандла (sha256 = пину scripts/c12r_pins.json, все его
#       файлы, fe_models [A, B, D'], sha A / B = пинам AHMED-SHA, sha D' и R1 = пинам k9) и собирает дерево кода
#       /tmp/v4b_own_code: ссылки на файлы кода V4B, а fe_v4/res — ресурсы бандла (семейства берут res от __file__);
#   (4) ячейка Engine 1 строит V1FE на [A, B, D'] манифеста бандла и грузит R1 (sha256 сверяется ещё раз).
# Пины бандла — из scripts/c12r_pins.json (release k9); без них сборка — DRAFT: ноутбук остановится на assert.
V4B_OWN_KERNEL = "casmi-c12r-v4b"
V4B_OWN_DS = "ahmedberatozer/casmi26-v4b-models"
V4B_OWN_UNREAD = ("fe_D.pt", "ranker_v4b.pkl")
V4B_OWN_FILES = ("MANIFEST.json", "fe_Dp.pt", "ranker_R1.pkl")      # out/v4b_own/<файл> в пинах кернела k9
C12R_PINS = config.PROJECT_ROOT / "scripts" / "c12r_pins.json"
K1_ZENODO = config.PROJECT_ROOT / "docs" / "c12r-records" / "k1" / "zenodo_record.json"
V4B_OWN_GUARD = """\
# V4B-OWN (kratosyan, --v4b-own; c12-R, docs/c12r-runbook.md §3.10): fe_D (DreamsFP) и ranker_v4b ahmed в этой сборке
# заменены нашими D' и R1 (выход кернела __KERNEL__).
# Сторож — до AHMED-SHA и до первого чтения входов: файл с этими именами (по realpath) в процессе ядра не открывается
# (аудит-хук на open из Python; подпроцессы и C-библиотеки он не видит — пути к этим файлам сборщик ищет в тексте всех
# ячеек), нарушения копятся в V4B_OWN_VIOLATIONS (assert в ячейке Engine 1).
V4B_OWN_FORBIDDEN = __FORBIDDEN__
V4B_OWN_VIOLATIONS = []
def _v4b_own_guard(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    try:
        _p = os.path.realpath(os.fsdecode(args[0]))
    except Exception:
        _p = os.fsdecode(args[0]) if isinstance(args[0], bytes) else str(args[0])
    if os.path.basename(_p) in V4B_OWN_FORBIDDEN:
        V4B_OWN_VIOLATIONS.append(_p)
        print('V4B-OWN GUARD violation:', _p, flush=True)
        raise PermissionError(f'V4B-OWN GUARD: {_p} must not be opened (--v4b-own)')
sys.addaudithook(_v4b_own_guard)
print('V4B-OWN GUARD armed:', V4B_OWN_FORBIDDEN, flush=True)
"""
V4B_OWN_UNREAD_LINE = ("AHMED_SHA_UNREAD = __UNREAD__   # --v4b-own: не открываются и не пинуются (сторож V4B-OWN выше)\n")
V4B_OWN_NOTPINNED = ("        bad += [f'{slug}/{r}: not pinned' for r in sorted(found - set(files))]\n",
                     "        bad += [f'{slug}/{r}: not pinned' for r in sorted(found - set(files) "
                     "- set(AHMED_SHA_UNREAD.get(slug, ())))]\n")
V4B_OWN_MAN_OLD = C7_MAN_OLD.split("print('V4CODE'")[0]           # MANIFEST V4B: в нём fe_D.pt и ranker_v4b.pkl
V4B_OWN_MAN_NEW = """\
# V4B-OWN (kratosyan, --v4b-own): вместо MANIFEST casmi26-v4b-models (в нём fe_D.pt и ranker_v4b.pkl) — MANIFEST бандла
# __KERNEL__ (out/v4b_own, формат V4B) под пинами scripts/c12r_pins.json.
# Файлы кода и FPNet A / B — из V4B (их сверил AHMED-SHA выше). Дерево кода /tmp/v4b_own_code: ссылки на файлы кода
# V4B, fe_v4/res — ресурсы семейств бандла (семейства берут res от своего __file__).
V4B_OWN_PINS = __PINS__   # sha256 out/v4b_own/<файл>: __PINSRC__
assert all(isinstance(_h, str) and len(_h) == 64 for _h in V4B_OWN_PINS.values()), ('V4B-OWN: draft build without the pins of __KERNEL__', V4B_OWN_PINS)
_v4o_man = find('__SLUG__/**/v4b_own/MANIFEST.json')
assert sha256(_v4o_man) == V4B_OWN_PINS['MANIFEST.json'], ('V4B-OWN: __SLUG__ is not the pinned version', _v4o_man)
V4B_OWN = os.path.dirname(_v4o_man)
MAN = json.load(open(_v4o_man))
bad = [rel for rel, h in sorted(MAN['files'].items())
       if not os.path.isfile(os.path.join(V4B_OWN, rel)) or sha256(os.path.join(V4B_OWN, rel)) != h]
assert not bad, f'V4B-OWN: bundle files differ from its MANIFEST.json: {bad}'
_v4o_pins = AHMED_SHA_PINS['__DS__']
assert [(m['name'], m['src'], m['file']) for m in MAN['fe_models']] == [('A', 'v4b', 'fe_A.pt'), ('B', 'v4b', 'fe_B.pt'), ("D'", 'bundle', 'fe_Dp.pt')], ('V4B-OWN: fe_models must be [A, B, D\\']', MAN['fe_models'])
assert [m['sha256'] for m in MAN['fe_models']] == [_v4o_pins['fe_A.pt'][1], _v4o_pins['fe_B.pt'][1], V4B_OWN_PINS['fe_Dp.pt']], 'V4B-OWN: fe_models sha256'
assert MAN['files']['fe_Dp.pt'] == V4B_OWN_PINS['fe_Dp.pt'] and MAN['ranker']['file'] == 'ranker_R1.pkl', 'V4B-OWN: D\\' / ranker file'
assert MAN['ranker']['sha256'] == MAN['files']['ranker_R1.pkl'] == V4B_OWN_PINS['ranker_R1.pkl'], 'V4B-OWN: ranker sha256'
V4B_OWN_FE = [os.path.join(V4MOD if m['src'] == 'v4b' else V4B_OWN, m['file']) for m in MAN['fe_models']]
V4B_OWN_RANKER = os.path.join(V4B_OWN, MAN['ranker']['file'])
import shutil as _v4o_shutil
_v4o_code, _v4o_res = '/tmp/v4b_own_code', os.path.join('fe_v4', 'res')
_v4o_shutil.rmtree(_v4o_code, ignore_errors=True)
for _dp, _dn, _fn in os.walk(V4CODE):
    _rel = os.path.relpath(_dp, V4CODE)
    if _rel == _v4o_res or _rel.startswith(_v4o_res + os.sep):
        _dn[:] = []
        continue
    os.makedirs(os.path.join(_v4o_code, _rel), exist_ok=True)
    for _f in _fn:
        os.symlink(os.path.join(_dp, _f), os.path.join(_v4o_code, _rel, _f))
os.symlink(os.path.join(V4B_OWN, 'res'), os.path.join(_v4o_code, _v4o_res))
V4CODE = _v4o_code
print(f"V4B-OWN: bundle {V4B_OWN} (MANIFEST {V4B_OWN_PINS['MANIFEST.json'][:12]}, run_id {MAN.get('run_id')}); fe_models", [os.path.basename(_p) for _p in V4B_OWN_FE], '| ranker', MAN['ranker']['file'], '| res', sorted(MAN['res']['families']), flush=True)
"""
V4B_OWN_V1FE = ("V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], "
                "device=dev)\n",
                "V = v1engine.V1FE(E, V4B_OWN_FE, MAN['families'], device=dev)   # V4B-OWN: [A, B, D'] (A, B — V4B; D' — "
                "бандл)\n")
V4B_OWN_RK = ("RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))\n",
              "assert sha256(V4B_OWN_RANKER) == V4B_OWN_PINS['ranker_R1.pkl'], ('V4B-OWN: ranker', V4B_OWN_RANKER)   "
              "# V4B-OWN: R1 бандла\nRK = pickle.load(open(V4B_OWN_RANKER, 'rb'))\n")
V4B_OWN_READY_AT = ("print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), "
                    "f'{time.time()-T0:.0f}s')\n")
V4B_OWN_READY = ("assert not V4B_OWN_VIOLATIONS, ('V4B-OWN GUARD violations', V4B_OWN_VIOLATIONS)\n"
                 "print('V4B-OWN: Engine 1 on', [os.path.basename(_p) for _p in V4B_OWN_FE], '+', "
                 "os.path.basename(V4B_OWN_RANKER), '| guard violations', len(V4B_OWN_VIOLATIONS), flush=True)\n")
V4B_OWN_NOTE = ("Engine 1's DreamsFP view fe_D and ranker ranker_v4b replaced by D' and R1 that we retrained with Ahmed "
                "Berat Özer's MIT training code on the same data (c12-R), with the family resources rebuilt by the same "
                "code: the output of our notebook __USER__/casmi-c12r-v4b; his fe_D.pt and ranker_v4b.pkl are never "
                "opened (an audit hook stops the notebook if anything tries) and are left out of the sha256 pins; FPNet A "
                "/ B and the engine code stay his pinned files")
V4B_OWN_ATTR_TEXT = """is MIT since 2026-10-13. His weights used here (FPNet A, B and full1) and his data `casmi26-v2-pool` and
  `casmi26-pubchem-tier` were produced by his public training code `ahmedberatozer/casmi26-training-code` (MIT,
  published 2026-10-19; the sha256 of the weight files match its README). Its records have gaps: no seeds recorded for
  FPNet B and full1 (the full1 command was reconstructed). His fe_D, ranker_v4b and family resources (fragnet stage
  A/B, prior tables) are not used here: engine 1 runs on D' (DreamsFP) and R1 (ranker) with family resources that we
  rebuilt by re-running that code on Kaggle (c12-R; output of our notebook `__USER__/casmi-c12r-v4b`; his code is
  Copyright (c) 2026 Ahmed Berat Özer, MIT, patched only for paths, fp16 on T4, CPU fp32 logits in the simulation and
  the D' view on CPU, and a deterministic adduct tie-break; the list is in NOTICE of that output).
  D' is fine-tuned from the DreaMS checkpoint "__TITLE__" (__CREATORS__), Zenodo record 10997887,
  https://zenodo.org/records/10997887, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/);
  fine-tuned (modified) by kratosyan, 2026 (the DreaMS architecture port is MIT, Copyright (c) 2024 Roman Bushuiev;
  full licence texts in LICENSE and NOTICE of that output). Every file of his five datasets attached here
  (`casmi26-fpnet-full1`, `casmi26-pubchem-tier`, `casmi26-v2-pool`, `casmi26-v3-models`, `casmi26-v4b-models`) is
  checked by size and sha256 against pins from our kernel `casmi-ahmed-sha` before use, except `fe_D.pt` and
  `ranker_v4b.pkl`, which are never opened (an audit hook stops the notebook if anything tries); the notebook stops on
  any mismatch.
  """


def v4b_own_pins(user: str) -> tuple[dict, dict | None]:
    """Пины бандла k9 из scripts/c12r_pins.json: ({файл out/v4b_own: sha256 | None}, запись кернела | None)."""
    pins = (json.loads(C12R_PINS.read_text()).get("kernels", {}) if C12R_PINS.is_file() else {})
    e = pins.get(f"{user}/{V4B_OWN_KERNEL}")
    if not e or e.get("status") != "PASS":
        return {f: None for f in V4B_OWN_FILES}, None
    return {f: e["files"].get(f"out/v4b_own/{f}") for f in V4B_OWN_FILES}, e


def v4b_own_ccby() -> tuple[str, str]:
    """Название и авторы записи Zenodo 10997887 дословно из записей k1 (docs/c12r-records/k1/zenodo_record.json)."""
    meta = json.loads(K1_ZENODO.read_text()).get("metadata") or {}
    creators = "; ".join((c.get("name") or (c.get("person_or_org") or {}).get("name") or "")
                         for c in meta.get("creators") or [])
    assert meta.get("title") and creators, ("нет title / creators в", K1_ZENODO)
    return meta["title"], creators


def v4b_own_attr(user: str) -> tuple[str, str]:
    """(старое, новое) для атрибуции AHMED-SHA с --v4b-own: веса ahmed без fe_D / ranker_v4b, абзац c12-R."""
    title, creators = v4b_own_ccby()
    return AHMED_SHA_ATTR[1], fill(V4B_OWN_ATTR_TEXT, {"__USER__": user, "__TITLE__": title, "__CREATORS__": creators})


def v4b_own_guard(user: str) -> str:
    return fill(V4B_OWN_GUARD, {"__KERNEL__": f"{user}/{V4B_OWN_KERNEL}", "__FORBIDDEN__": repr(V4B_OWN_UNREAD)})


def v4b_own_man_block(user: str) -> str:
    pins, e = v4b_own_pins(user)
    src = (f"{user}/{V4B_OWN_KERNEL} v{e['version']}, run_id {e['run_id']}" if e else
           f"DRAFT: no pin of {user}/{V4B_OWN_KERNEL} in scripts/c12r_pins.json")
    return fill(V4B_OWN_MAN_NEW, {"__PINS__": repr(pins), "__PINSRC__": src, "__DS__": V4B_OWN_DS}).replace(
        "__KERNEL__", f"{user}/{V4B_OWN_KERNEL}").replace("__SLUG__", V4B_OWN_KERNEL)


def patch_v4b_own(nb: dict, user: str) -> str:
    """--v4b-own: ячейка настройки — MANIFEST бандла вместо MANIFEST V4B (сторож и пины без двух файлов ставит
    patch_pin_ahmed_sha); ячейка Engine 1 — V1FE на [A, B, D'] бандла, R1 бандла, assert на нарушения сторожа.
    → заметка первой ячейки."""
    patch_cell(nb, AHMED_SHA_MARK, [(V4B_OWN_MAN_OLD, v4b_own_man_block(user))])
    patch_cell(nb, V4B_OWN_V1FE[0], [V4B_OWN_V1FE, V4B_OWN_RK, (V4B_OWN_READY_AT, V4B_OWN_READY_AT + V4B_OWN_READY)])
    return V4B_OWN_NOTE.replace("__USER__", user)


def _v4b_own_lit(v: str) -> bool:
    return any(x in v for x in V4B_OWN_UNREAD) or "fe_D." in v or "ranker_v4b" in v


def check_v4b_own(nb: dict, meta: dict, user: str, fixes: tuple = ()) -> None:
    """--v4b-own по AST всех ячеек и метаданным: сторож (def _v4b_own_guard и sys.addaudithook(_v4b_own_guard) — по разу,
    на верхнем уровне ячейки настройки, раньше вызова _ahmed_sha_check и любого вызова со строкой — именем файла ahmed);
    V4B_OWN_FORBIDDEN = V4B_OWN_UNREAD, AHMED_SHA_UNREAD = {V4B: V4B_OWN_UNREAD}, строка «not pinned» с AHMED_SHA_UNREAD;
    строковые литералы с fe_D.pt / ranker_v4b.pkl — только в этих двух присваиваниях (ни одного пути к ним); MANIFEST
    V4B не читается (MAN — из бандла), V4B_OWN_PINS = пинам scripts/c12r_pins.json; V1FE — на V4B_OWN_FE, RK — из
    V4B_OWN_RANKER, assert на V4B_OWN_VIOLATIONS; кернел бандла — в kernel_sources; ячейка 0: заметка и атрибуция.
    Иначе ValueError."""
    bad, at = [], {"hook": [], "def": [], "call": [], "forb": [], "unread": [], "pins": []}
    names, base = _ahmed_names()
    first_read = None
    texts = ["".join(c["source"]) for c in nb["cells"]]
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        tree = ast.parse(texts[i])
        allowed = set()
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("V4B_OWN_FORBIDDEN", "AHMED_SHA_UNREAD")
                                                 for t in n.targets):
                key = "forb" if n.targets[0].id == "V4B_OWN_FORBIDDEN" else "unread"
                at[key].append((i, n.lineno))
                try:
                    val = ast.literal_eval(n.value)
                except ValueError:
                    val = None
                want = V4B_OWN_UNREAD if key == "forb" else {V4B_OWN_DS: V4B_OWN_UNREAD}
                if val != want:
                    bad.append(f"{n.targets[0].id} = {val!r} ≠ {want!r}")
                allowed |= {id(x) for x in ast.walk(n.value)}
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "V4B_OWN_PINS" for t in n.targets):
                at["pins"].append((i, n.lineno))
                try:
                    if ast.literal_eval(n.value) != v4b_own_pins(user)[0]:
                        bad.append("V4B_OWN_PINS ≠ scripts/c12r_pins.json")
                except ValueError:
                    bad.append("V4B_OWN_PINS — не литерал")
            elif isinstance(n, ast.FunctionDef) and n.name == "_v4b_own_guard":
                at["def"].append((i, n.lineno))
            elif (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                  and _call_name(n.value.func) == "sys.addaudithook"):
                if [ast.unparse(a) for a in n.value.args] == ["_v4b_own_guard"]:
                    at["hook"].append((i, n.lineno))
        for n in ast.walk(tree):
            pos = (i, getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in allowed and _v4b_own_lit(n.value):
                bad.append(f"литерал с файлом ahmed вне сторожа: ячейка {i} строка {pos[1]}: {n.value[:60]!r}")
            if isinstance(n, ast.Call):
                if _call_name(n.func) == "_ahmed_sha_check":
                    at["call"].append(pos)
                lits = [a.value for a in ast.walk(n) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if any(_ahmed_lit_hit(v, names, base) for v in lits) and (first_read is None or pos < first_read):
                    first_read = pos
    for k, what in (("hook", "sys.addaudithook(_v4b_own_guard)"), ("def", "def _v4b_own_guard"),
                    ("forb", "V4B_OWN_FORBIDDEN ="), ("unread", "AHMED_SHA_UNREAD ="), ("pins", "V4B_OWN_PINS ="),
                    ("call", "_ahmed_sha_check(…)")):
        if len(at[k]) != 1:
            bad.append(f"{what}: {len(at[k])} раз (нужно 1)")
    if not bad:
        hook, call = at["hook"][0], at["call"][0]
        if not (at["def"][0] < hook and hook[0] == call[0] and hook < call[:2]):
            bad.append(f"сторож не до AHMED-SHA своей ячейки: def {at['def']}, hook {hook}, check {call}")
        if first_read is not None and first_read[:2] < hook:
            bad.append(f"файлы ahmed ищутся раньше сторожа: {first_read} < {hook}")
        if "AHMED_SHA_UNREAD.get(slug, ())" not in texts[call[0]]:
            bad.append("AHMED-SHA считает непрочитанные файлы «лишними»")
    joined = "\n".join(texts[i] for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    for s, what in ((V4B_OWN_MAN_OLD, "сверка MANIFEST V4B"), (V4B_OWN_V1FE[0], "V1FE на fe_models V4B"),
                    (V4B_OWN_RK[0], "ranker из V4MOD"), ("os.path.join(V4MOD, 'MANIFEST.json')", "MANIFEST V4B")):
        if s in joined:
            bad.append(f"осталась {what}")
    for s, what in ((V4B_OWN_V1FE[1], "V1FE на V4B_OWN_FE"), (V4B_OWN_RK[1], "R1 из бандла"),
                    (V4B_OWN_READY, "assert на нарушения сторожа"), (v4b_own_man_block(user), "блок MANIFEST бандла"),
                    (v4b_own_guard(user), "сторож")):
        if joined.count(s) != 1:
            bad.append(f"нет (или не один) {what}")
    if f"{user}/{V4B_OWN_KERNEL}" not in meta["kernel_sources"]:
        bad.append(f"{user}/{V4B_OWN_KERNEL} нет в kernel_sources")
    if V4B_OWN_DS not in meta["dataset_sources"]:
        bad.append(f"{V4B_OWN_DS} нет в dataset_sources (код и FPNet A / B)")
    head = texts[0] if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown" else ""
    if V4B_OWN_NOTE.replace("__USER__", user) not in head or _fixed(v4b_own_attr(user)[1], fixes) not in head:
        bad.append("в ячейке 0 нет заметки / атрибуции V4B-OWN")
    if bad:
        raise ValueError(f"--v4b-own: {bad}")


# --e1-mix (диагностика c21, EXPERIMENTS §52; kratosyan): Engine 1 ahmed, в котором его «условные» артефакты заменены
# артефактами c12-R по одному — чтобы разложить Δ c21 − c19 на LB по заменам (сборки — не финалы). Спецификация
# «res=A|O,d=D|Dp,ranker=v4b|R0|R1» (по умолчанию A, D, v4b — это c19):
#   res=O       — ресурсы семейств бандла k9 (дерево кода /tmp/e1mix_code, как у --v4b-own);
#   d=Dp        — fe_Dp.pt бандла вместо fe_D.pt на третьем месте V1FE;
#   ranker=R0   — ranker_R0.pkl выхода k8a-r (наш ранкер на виде D и ресурсах ahmed), R1 — ranker_R1.pkl бандла.
# Файлы ahmed — под всеми пинами AHMED-SHA, MANIFEST V4B сверяется как в c19 (сторожа нет: его файлы, которые не
# используются, только хешируются); файлы c12-R — по sha256 пинов scripts/c12r_pins.json (без пинов — DRAFT, assert).
E1MIX_KEYS = {"res": ("A", "O"), "d": ("D", "Dp"), "ranker": ("v4b", "R0", "R1")}
E1MIX_R0_KERNEL = "casmi-c12r-rank-a-r"
E1MIX_R0_FILE = "out/ranker_R0.pkl"
E1MIX_BLOCK = """\
# E1-MIX (kratosyan, --e1-mix; диагностика c21, не финал — EXPERIMENTS §52): Engine 1 ahmed, в котором часть его
# артефактов заменена артефактами c12-R (res=O — ресурсы семейств бандла __K9__, d=Dp — его fe_Dp.pt, ranker=R1 —
# его ranker_R1.pkl, ranker=R0 — ranker_R0.pkl выхода __R0K__); остальное — как в c19.
E1MIX = __SPEC__
E1MIX_PINS = __PINS__   # sha256: __PINSRC__
assert all(isinstance(_h, str) and len(_h) == 64 for _h in E1MIX_PINS.values()), ('E1-MIX: draft build without the pins', E1MIX_PINS)
assert [m['file'] for m in MAN['fe_models']] == ['fe_A.pt', 'fe_B.pt', 'fe_D.pt'], ('E1-MIX: fe_models of V4B', MAN['fe_models'])
E1MIX_FE = [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']]
E1MIX_RANKER = os.path.join(V4MOD, MAN['ranker']['file'])
E1MIX_RES = os.path.join(V4CODE, 'fe_v4', 'res')
if 'MANIFEST.json' in E1MIX_PINS:
    _e1m_man = find('__K9SLUG__/**/v4b_own/MANIFEST.json')
    assert sha256(_e1m_man) == E1MIX_PINS['MANIFEST.json'], ('E1-MIX: __K9SLUG__ is not the pinned version', _e1m_man)
    E1MIX_BUNDLE = os.path.dirname(_e1m_man)
    _e1m_bman = json.load(open(_e1m_man))
    _e1m_bad = [rel for rel, h in sorted(_e1m_bman['files'].items())
                if not os.path.isfile(os.path.join(E1MIX_BUNDLE, rel)) or sha256(os.path.join(E1MIX_BUNDLE, rel)) != h]
    assert not _e1m_bad, f'E1-MIX: bundle files differ from its MANIFEST.json: {_e1m_bad}'
    assert _e1m_bman['families'] == MAN['families'], ('E1-MIX: families', _e1m_bman['families'], MAN['families'])
if E1MIX['d'] == 'Dp':
    E1MIX_FE[2] = os.path.join(E1MIX_BUNDLE, 'fe_Dp.pt')
    assert sha256(E1MIX_FE[2]) == E1MIX_PINS['fe_Dp.pt'] == _e1m_bman['files']['fe_Dp.pt'], ('E1-MIX: fe_Dp sha256', E1MIX_FE[2])
if E1MIX['ranker'] == 'R1':
    E1MIX_RANKER = os.path.join(E1MIX_BUNDLE, 'ranker_R1.pkl')
elif E1MIX['ranker'] == 'R0':
    E1MIX_RANKER = find('__R0SLUG__/**/ranker_R0.pkl')
if E1MIX['ranker'] != 'v4b':
    assert sha256(E1MIX_RANKER) == E1MIX_PINS[os.path.basename(E1MIX_RANKER)], ('E1-MIX: ranker sha256', E1MIX_RANKER)
if E1MIX['res'] == 'O':
    import shutil as _e1m_shutil
    _e1m_code, _e1m_res = '/tmp/e1mix_code', os.path.join('fe_v4', 'res')
    _e1m_shutil.rmtree(_e1m_code, ignore_errors=True)
    for _dp, _dn, _fn in os.walk(V4CODE):
        _rel = os.path.relpath(_dp, V4CODE)
        if _rel == _e1m_res or _rel.startswith(_e1m_res + os.sep):
            _dn[:] = []
            continue
        os.makedirs(os.path.join(_e1m_code, _rel), exist_ok=True)
        for _f in _fn:
            os.symlink(os.path.join(_dp, _f), os.path.join(_e1m_code, _rel, _f))
    E1MIX_RES = os.path.join(E1MIX_BUNDLE, 'res')
    os.symlink(E1MIX_RES, os.path.join(_e1m_code, _e1m_res))
    V4CODE = _e1m_code
print('E1-MIX:', E1MIX, '| fe', [os.path.basename(_p) for _p in E1MIX_FE], '| ranker', E1MIX_RANKER, '| res', E1MIX_RES,
      '| pins', {k: v[:12] for k, v in E1MIX_PINS.items()}, flush=True)
"""
E1MIX_V1FE = (V4B_OWN_V1FE[0], "V = v1engine.V1FE(E, E1MIX_FE, MAN['families'], device=dev)   # E1-MIX\n")
E1MIX_RK = (V4B_OWN_RK[0], "RK = pickle.load(open(E1MIX_RANKER, 'rb'))   # E1-MIX (sha256 сверен в ячейке настройки)\n")
E1MIX_READY = ("print('E1-MIX: Engine 1 on', [os.path.basename(_p) for _p in E1MIX_FE], '+', os.path.basename(E1MIX_RANKER), "
               "'| res', E1MIX_RES, flush=True)\n")
E1MIX_DESC = {"res": {"O": "the family resources (fragnet stage A/B, prior tables, analog / fragment tables) rebuilt by "
                           "our notebook __USER__/casmi-c12r-res"},
              "d": {"Dp": "the DreamsFP view D' instead of his fe_D (output of __USER__/casmi-c12r-fed: fine-tuned "
                          "(modified) by kratosyan, 2026 from the DreaMS checkpoint \"__TITLE__\" (__CREATORS__), "
                          "Zenodo record 10997887, https://zenodo.org/records/10997887, licensed under CC BY 4.0 "
                          "(https://creativecommons.org/licenses/by/4.0/))"},
              "ranker": {"R0": "the ranker R0 that we retrained on his D view and his family resources (output of "
                                "__USER__/casmi-c12r-rank-a-r)",
                         "R1": "the ranker R1 that we retrained on D' and our family resources"}}


def parse_e1_mix(s: str) -> dict:
    """«res=O,d=Dp» → {'res': 'O', 'd': 'Dp', 'ranker': 'v4b'}; ключи и значения — E1MIX_KEYS, хотя бы одна замена."""
    spec = {k: v[0] for k, v in E1MIX_KEYS.items()}
    seen = set()
    for tok in s.split(","):
        k, _, v = tok.strip().partition("=")
        if k not in E1MIX_KEYS or v not in E1MIX_KEYS[k] or k in seen:
            raise ValueError(f"--e1-mix: {tok!r} (ключи и значения: {E1MIX_KEYS}, каждый ключ — один раз)")
        seen.add(k)
        spec[k] = v
    if spec == {k: v[0] for k, v in E1MIX_KEYS.items()}:
        raise ValueError("--e1-mix без замен (это c19)")
    return spec


def e1_mix_pins(spec: dict, user: str) -> tuple[dict, list[str]]:
    """({файл: sha256 | None} файлов c12-R, которые читает вариант, [источники пинов]): MANIFEST.json бандла k9 — если нужен
    бандл (res=O, d=Dp или R1), fe_Dp.pt, ranker_R1.pkl (пины k9), ranker_R0.pkl (пин k8a-r)."""
    k9, e9 = v4b_own_pins(user)
    pins, src = {}, []
    if spec["res"] == "O" or spec["d"] == "Dp" or spec["ranker"] == "R1":
        pins["MANIFEST.json"] = k9["MANIFEST.json"]
        src.append(f"{user}/{V4B_OWN_KERNEL} v{e9['version']}, run_id {e9['run_id']}" if e9 else
                   f"DRAFT: no pin of {user}/{V4B_OWN_KERNEL}")
    if spec["d"] == "Dp":
        pins["fe_Dp.pt"] = k9["fe_Dp.pt"]
    if spec["ranker"] == "R1":
        pins["ranker_R1.pkl"] = k9["ranker_R1.pkl"]
    if spec["ranker"] == "R0":
        allk = json.loads(C12R_PINS.read_text()).get("kernels", {}) if C12R_PINS.is_file() else {}
        e0 = allk.get(f"{user}/{E1MIX_R0_KERNEL}")
        ok = bool(e0) and e0.get("status") == "PASS"
        pins["ranker_R0.pkl"] = e0["files"].get(E1MIX_R0_FILE) if ok else None
        src.append(f"{user}/{E1MIX_R0_KERNEL} v{e0['version']}, run_id {e0['run_id']}" if ok else
                   f"DRAFT: no pin of {user}/{E1MIX_R0_KERNEL}")
    return pins, src


def e1_mix_kernels(spec: dict, user: str) -> list[str]:
    pins, _ = e1_mix_pins(spec, user)
    return ([f"{user}/{V4B_OWN_KERNEL}"] if "MANIFEST.json" in pins else []) + (
        [f"{user}/{E1MIX_R0_KERNEL}"] if "ranker_R0.pkl" in pins else [])


def e1_mix_block(spec: dict, user: str) -> str:
    pins, src = e1_mix_pins(spec, user)
    return fill(E1MIX_BLOCK, {"__SPEC__": repr(spec), "__PINS__": repr(pins), "__PINSRC__": "; ".join(src)}).replace(
        "__K9SLUG__", V4B_OWN_KERNEL).replace("__R0SLUG__", E1MIX_R0_KERNEL).replace(
        "__K9__", f"{user}/{V4B_OWN_KERNEL}").replace("__R0K__", f"{user}/{E1MIX_R0_KERNEL}")


def e1_mix_note(spec: dict, user: str) -> str:
    parts = [E1MIX_DESC[k][v] for k, v in spec.items() if v != E1MIX_KEYS[k][0]]
    txt = ("E1-MIX diagnostic build (not a final; splits the leaderboard change of the c12-R build c21 by "
           "replacement): engine 1 of Ahmed Berat Özer runs with " + "; ".join(parts).replace("__USER__", user)
           + ", all retrained or rebuilt with his MIT training code on Kaggle; everything else as in c19")
    if spec["d"] == "Dp":
        title, creators = v4b_own_ccby()
        txt = txt.replace("__TITLE__", title).replace("__CREATORS__", creators)
    return txt


def patch_e1_mix(nb: dict, spec: dict, user: str) -> str:
    """--e1-mix: ячейка настройки — блок E1-MIX сразу после сверки MANIFEST V4B; ячейка Engine 1 — V1FE на E1MIX_FE,
    ранкер из E1MIX_RANKER, строка E1-MIX после «engine ready». → заметка первой ячейки."""
    patch_cell(nb, AHMED_SHA_MARK, [(C7_MAN_OLD, C7_MAN_OLD + e1_mix_block(spec, user))])
    patch_cell(nb, E1MIX_V1FE[0], [E1MIX_V1FE, E1MIX_RK, (V4B_OWN_READY_AT, V4B_OWN_READY_AT + E1MIX_READY)])
    return e1_mix_note(spec, user)


def check_e1_mix(nb: dict, meta: dict, spec: dict, user: str) -> None:
    """--e1-mix: блок E1-MIX ровно один и сразу после сверки MANIFEST V4B (в той же ячейке, что AHMED-SHA, после вызова
    _ahmed_sha_check); литерал E1MIX = spec, E1MIX_PINS = пинам scripts/c12r_pins.json; V1FE — на E1MIX_FE, RK — из
    E1MIX_RANKER (старых строк нет), строка E1-MIX после «engine ready»; кернелы c12-R — в kernel_sources. Иначе ValueError."""
    bad = []
    texts = ["".join(c["source"]) for c in nb["cells"]]
    code = [t for t, c in zip(texts, nb["cells"]) if c["cell_type"] == "code"]
    joined = "\n".join(code)
    blk = e1_mix_block(spec, user)
    if joined.count(blk) != 1:
        bad.append("нет (или не один) блок E1-MIX")
    else:
        t = next(t for t in code if blk in t)
        if C7_MAN_OLD + blk not in t:
            bad.append("блок E1-MIX не сразу после сверки MANIFEST V4B")
        if AHMED_SHA_MARK not in t or "_ahmed_sha_check(AHMED_SHA_PINS)" not in t or \
                t.index("_ahmed_sha_check(AHMED_SHA_PINS)") > t.index(blk):
            bad.append("блок E1-MIX не после AHMED-SHA своей ячейки")
        try:
            if _assign_value(t, "E1MIX") != spec:
                bad.append("E1MIX ≠ спецификации")
            if _assign_value(t, "E1MIX_PINS") != e1_mix_pins(spec, user)[0]:
                bad.append("E1MIX_PINS ≠ scripts/c12r_pins.json")
        except (KeyError, ValueError) as e:
            bad.append(f"литералы E1-MIX: {e}")
    for s, what in ((E1MIX_V1FE[0], "V1FE на fe_models V4B"), (E1MIX_RK[0], "ранкер из V4MOD")):
        if s in joined:
            bad.append(f"осталась строка «{what}»")
    for s, what in ((E1MIX_V1FE[1], "V1FE на E1MIX_FE"), (E1MIX_RK[1], "ранкер из E1MIX_RANKER"),
                    (V4B_OWN_READY_AT + E1MIX_READY, "строка E1-MIX после «engine ready»")):
        if joined.count(s) != 1:
            bad.append(f"нет (или не одна) {what}")
    for k in e1_mix_kernels(spec, user):
        if k not in meta["kernel_sources"]:
            bad.append(f"{k} нет в kernel_sources")
    if V4B_OWN_DS not in meta["dataset_sources"]:
        bad.append(f"{V4B_OWN_DS} нет в dataset_sources")
    head = texts[0] if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown" else ""
    if e1_mix_note(spec, user) not in head:
        bad.append("в ячейке 0 нет заметки E1-MIX")
    if bad:
        raise ValueError(f"--e1-mix: {bad}")


def _assign_value(src: str, name: str):
    """Литерал верхнего уровня `name = …` в тексте ячейки (KeyError — нет, ValueError — не литерал)."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def patch_l0(nb: dict, args) -> list[str]:
    """Шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8): --gl-covered-only final и --fill-empty-ours.
    Каждая замена — ровно одно вхождение (patch_cell). → заметки для первой ячейки."""
    notes = []
    if args.gl_covered_only == "all":
        raise NotImplementedError(GLC_ALL_ERR)
    if args.gl_covered_only:
        patch_cell(nb, GLC_OVERLAY_OLD, [(GLC_OVERLAY_OLD, GLC_OVERLAY_NEW)])
        patch_cell(nb, "def _factorial_entry(scope):", [(GLC_GL_OLD, GLC_GL_NEW), (GLC_ICE_OLD, GLC_ICE_NEW),
                                                         (FACTORIAL_CALL, FACTORIAL_CALL + GLC_STATS_PRINT)])
        i_ov = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
                    and GLC_OVERLAY_NEW in "".join(c["source"]))
        nb["cells"].insert(i_ov, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                  "source": GL_COVERED_CELL.splitlines(keepends=True)})
        notes.append("isomer-combiner step 0 (covered-only): in the final fusion (the metric-identity overlay and the "
                     "E005-E007 rerank_row) the same-formula GLACIER re-rank and the ICEBERG fallback move only the "
                     "members that have a simulator score, between their own slots; members without a score keep the "
                     "slot of the fused score (E006 gave them z = 0)")
    if args.fill_empty_ours:
        patch_cell(nb, "def _factorial_entry(scope):", [
            ("def _factorial_entry(scope):\n", FILL_CONST + "def _factorial_entry(scope):\n"),
            (FILL_NOENG_OLD, FILL_NOENG_NEW), (GAP_REPORT_OLD, GAP_REPORT_OLD + FILL_REPORT)])
        notes.append(f"isomer-combiner step 0 (fill-empty-ours): a molecule without an engine-2 list and without real "
                     f"candidates (only the 'CCO' placeholder) gets our {args.ours_model} list (top 25), in the final "
                     f"fusion and as a last guard before submission.csv")
    return notes


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def n1a_source(path, e006_cell: str) -> tuple[str, str]:
    """Блок N1A и лог PubChem из скачанного ноутбука (ahmedberatozer v15 яч. 21 = seyit яч. 29): только разбор JSON,
    ничего не исполняется. sha256 обоих и встроенных модулей — пины; остаток ячейки = ячейка ICE/GLACIER нашего E006.
    Блок — от строки «# ---- N1A_MCE » до конца строки «# ---- /N1A_MCE …»; лог — между печатями ICE и GL rerank stats.
    Расхождение — ValueError."""
    cells = ["".join(c["source"]) for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]
    hit = [s for s in cells if N1A_BLOCK_START in s]
    if len(hit) != 1:
        raise ValueError(f"--n1a {path}: ячеек кода с «{N1A_BLOCK_START.strip()}» {len(hit)}, нужна ровно одна "
                         "(ahmedberatozer/casmi26-v15-n1a, яч. 21)")
    s = hit[0]
    a = s.index(N1A_BLOCK_START)
    if (a and s[a - 1] != "\n") or s.count(N1A_BLOCK_START) != 1 or s.count(N1A_BLOCK_END) != 1:
        raise ValueError(f"--n1a {path}: метки блока N1A не по одной или не с начала строки")
    b = s.find("\n", s.index(N1A_BLOCK_END)) + 1
    if b <= a or s.count(N1A_AT_ICESTATS) != 1 or s.count(N1A_AT_GLSTATS) != 1:
        raise ValueError(f"--n1a {path}: нет конца блока N1A или печатей ICE / GL rerank stats (по одной)")
    pa, pb = s.index(N1A_AT_ICESTATS) + len(N1A_AT_ICESTATS), s.index(N1A_AT_GLSTATS)
    if not b <= pa <= pb:
        raise ValueError(f"--n1a {path}: лог PubChem не между печатями ICE и GL rerank stats после блока")
    block, pclog = s[a:b], s[pa:pb]
    bad = [n for n, t, h in (("блок N1A", block, N1A_BLOCK_SHA256), ("лог PubChem", pclog, N1A_PCLOG_SHA256))
           if _sha_text(t) != h]
    if bad:
        raise ValueError(f"--n1a {path}: sha256 не совпал с пином ({', '.join(bad)}): это не блок ahmedberatozer v15 / "
                         "seyitkaangunes, который проверен и встроен дословно")
    if s[:a] + s[b:pa] + s[pb:] != e006_cell:
        raise ValueError(f"--n1a {path}: ячейка без блока N1A и лога PubChem — не ячейка ICE/GLACIER нашего E006 "
                         "(блок написан под другую ячейку)")
    lits = {}
    for node in ast.parse(block).body:
        name = getattr(node.targets[0], "id", "") if isinstance(node, ast.Assign) and len(node.targets) == 1 else ""
        if name in N1A_LITERAL_SHA256:
            lits[name] = _sha_text("".join(ast.literal_eval(node.value.args[0])))
    if lits != N1A_LITERAL_SHA256:
        raise ValueError(f"--n1a {path}: встроенные glb_core.py / glb_driver.py не совпали с пинами: {lits}")
    return block, pclog


def n1a_edits(args) -> list[tuple[str, str]]:
    """Правки сборщика в блоке N1A (по порядку в тексте; каждая — ровно одно вхождение): N1-BUDGET (--n1-budget),
    N1-JOINT (--n1-joint: v22 яч. 21), N1-GAP-GUARD (--ours-gap-beta: конфиг, фильтр до драйвера, real в строке драйвера —
    после фильтра, страховка после драйвера и упражнение коммита), N1-SOFT и логи (всегда)."""
    joint, guard = bool(args.n1_joint), bool(args.ours_gap_beta)
    edits = []
    if getattr(args, "own_gl", False):          # OWN-GL: пин фасада casmi-glr вместо gl_runner.py casmi26-glacier
        edits.append((OWN_GL_N1_OLD, OWN_GL_N1_NEW.format(facade=glr_release()["facade_sha256"])))
    if args.n1_budget is not None:
        edits.append((N1A_BUDGET_OLD, N1A_BUDGET_NEW.format(budget=float(args.n1_budget))))
    if joint:
        edits.append(N1J_CONFIG)
    if guard:
        edits += [(N1G_CONFIG_AT, N1G_CONFIG_AT + N1G_CONFIG), (N1G_PRE_AT, N1G_PRE), N1G_DRVLOG,
                  (N1G_FILTER_AT, N1G_FILTER + N1G_FILTER_AT)]
    edits += [(N1S_OLD, N1S_NEW), (N1A_END_AT, "\n" + (N1J_COVERAGE if joint else "") + N1A_LOG + N1A_BLOCK_END)]
    return edits


def n1a_block(args, e006_cell: str) -> tuple[str, str]:
    """(шапка + блок N1A с правками сборщика, лог PubChem) — для вставки в ячейку ICE/GLACIER."""
    block, pclog = n1a_source(args.n1a, e006_cell)
    head = _subst(N1A_HEADER, [OWN_GL_HDR]) if getattr(args, "own_gl", False) else N1A_HEADER
    return head + _subst(block, n1a_edits(args)), pclog


def n1_doc(args) -> str:
    """Пункт описания раздела 7 (ячейка-строка '''…''': без кавычек ''' и обратных косых)."""
    s = ("- **N1A (this fork):** molecules without a real [M+H]+ spectrum get GLACIER scores from their [M+NH4]+ / "
         "[M-H2O+H]+ spectra converted to [M+H]+ proxies (seyitkaangunes; as in ahmedberatozer v15).")
    if args.n1_joint:
        s += (" With the N1 challenger (flexonafft v47; ahmedberatozer v22) the final same-formula re-rank of these "
              "molecules uses ICEBERG and the proxy GLACIER together.")
    if args.ours_gap_beta:
        s += (f" Here proxies are kept only for molecules with a finite ICEBERG score; the other molecules keep the "
              f"{args.ours_model} gap vote. In the final pass a row whose finite ICEBERG scores all lie outside the "
              f"40-candidate window drops the proxy and takes the same branch as without N1, but its PubChem and fused "
              f"lists were already re-ranked with the proxy (as in v22).")
    assert "'''" not in s and "\\" not in s
    return s + "\n"


def n1_attr(args) -> str:
    """Пункты блока Attribution первой ячейки (N1A, челленджер, N1-GAP-GUARD, лицензии). Лицензии — одинаково для всех
    источников N1: своей лицензии на добавленный код никто не объявляет; «declares Apache-2.0» — унаследованная ячейка
    credits E006 про ноутбук-источник (у seyit / v15 / v22 яч. 3, у flexonafft и dmitrii тоже)."""
    s = """- N1A proxy GLACIER (`--n1a`): seyitkaangunes (`casmi26-e006-n1a-cc-by-chebi-lb-0-452`, originator) as integrated in
  ahmedberatozer `casmi26-v15-n1a` (cell 21 block, byte-identical; embedded verbatim with the bench modules
  glb_core.py / glb_driver.py, sha256-pinned). Proxies are scored by the attached `casmi26-glacier` package (see the
  ICEBERG / GLACIER bullets).
"""
    if getattr(args, "own_gl", False):
        s = _subst(s, [OWN_GL_N1_ATTR])
    if args.n1_joint:
        s += """- N1 challenger (`--n1-joint`): flexonafft (`casmi26-closing-the-evidence-gap` v47, scriptVersionId 360486019, as cited
  by ahmedberatozer v22 and dmitriigluzdov), edits as in ahmedberatozer `casmi26-v22-n1-challenger` (the same edits are in
  dmitriigluzdov `casmi-26-the-data-behind-spectra-to-structures` since V16): N1_COMPLEMENT = False and joint ICEBERG +
  proxy GLACIER in the final same-formula re-rank of the treatment rows.
"""
    if args.ours_gap_beta:
        s += ("  This build keeps proxies only for molecules with a finite ICEBERG score (our gap vote stays elsewhere); in\n"
              "  the final pass a row without a finite ICEBERG score inside the 40-candidate window takes the gap-vote\n"
              "  branch, while its earlier PubChem and fused re-ranks still use the proxy as in v22.\n")
    s += ("""- Licences of the N1 sources: seyitkaangunes, ahmedberatozer (v15, v22) and flexonafft declare no licence for their
  own additions (seyitkaangunes and flexonafft: upstream code and datasets keep their own licences). Their inherited E006
  credits cell says that the source notebook declares Apache-2.0; public Kaggle notebooks default to Apache-2.0 (not yet
  confirmed on the notebook pages). flexonafft notes that Ahmed Berat Özer's datasets are published as non-commercial.
""" if args.n1_joint else """- Licences of the N1 sources: seyitkaangunes and ahmedberatozer (v15) declare no licence for their own additions
  (seyitkaangunes: upstream code and datasets keep their own licences). Their inherited E006 credits cell says that the
  source notebook declares Apache-2.0; public Kaggle notebooks default to Apache-2.0 (not yet confirmed on the notebook
  pages).
""")
    return s


def n1j_pairs(args) -> list[tuple[str, str]]:
    """--n1-joint: замены в ячейке _factorial_entry (v22 яч. 33; вызов перестановки — `[{}, gl]` c-линии или GLC_GL_NEW
    m-линии с --gl-covered-only); с --ours-gap-beta — N1-GAP-GUARD по окну (N1G_WIN, перед `before = list(candidates)`)."""
    return [(N1J_AUDIT_AT, N1J_AUDIT_AT + N1J_AUDIT), N1J_CMT,
            (GLC_GL_NEW, N1J_GLC_NEW) if args.gl_covered_only else N1J_GL,
            (N1J_BRANCH_AT, N1J_BRANCH_AT + N1J_BRANCH), (N1J_REP_AT, N1J_REP_AT + N1J_REP_ADD),
            (N1J_FV_AT, N1J_FV_AT + N1J_FV)] + ([(N1G_WIN_AT, N1G_WIN + N1G_WIN_AT)] if args.ours_gap_beta else [])


def patch_n1(nb: dict, args) -> list[str]:
    """--n1a / --n1-joint / --n1-budget: блок N1A (с правками n1a_edits) — в ячейку ICE/GLACIER после try GLACIER и
    перед gl_of, лог PubChem — перед печатью GL rerank stats; пункт описания раздела 7; N1_REPORT — в run_manifest;
    --n1-joint — правки v22 в _factorial_entry (c-линия — `[{}, gl]`, с --gl-covered-only — GLC_GL_NEW: N1-строки
    варианта по gl_fuse.rerank_multi([ice, gl]), прочие — _rerank_covered). Каждая замена — ровно одно вхождение
    (patch_cell). Вызывается после patch_l0. → заметки первой ячейки."""
    src = [s for s in ("".join(c["source"]) for c in json.load(open(args.src))["cells"] if c["cell_type"] == "code")
           if N1A_AT_GLOF in s]
    assert len(src) == 1, ("N1A: ячейка ICE/GLACIER скачанного E006", len(src))
    blk, pclog = n1a_block(args, src[0])
    patch_cell(nb, N1A_AT_GLOF, [(N1A_AT_GLFAIL + N1A_AT_GLOF, N1A_AT_GLFAIL + blk + N1A_AT_GLOF),
                                 (N1A_AT_ICESTATS + N1A_AT_GLSTATS, N1A_AT_ICESTATS + pclog + N1A_AT_GLSTATS)])
    patch_cell(nb, N1A_DOC_AT, [(N1A_DOC_AT, N1A_DOC_AT + n1_doc(args))])
    patch_cell(nb, PC_OURS_MANIFEST_AT, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + N1A_MANIFEST_ADD)])
    notes = ["N1A proxy GLACIER (seyitkaangunes/casmi26-e006-n1a-cc-by-chebi-lb-0-452, block as in "
             "ahmedberatozer/casmi26-v15-n1a): molecules without a real [M+H]+ spectrum get GLACIER scores from their "
             "[M+NH4]+ / [M-H2O+H]+ spectra converted to [M+H]+ proxies (bench modules glb_core.py / glb_driver.py "
             "embedded verbatim, sha256-checked; any N1 failure, also on the commit, is only logged and leaves the "
             "molecules without proxies on that run)"]
    if args.n1_joint:
        patch_cell(nb, "def _factorial_entry(scope):", n1j_pairs(args))
        notes.append("the N1 challenger of flexonafft (casmi26-closing-the-evidence-gap v47; edits as in "
                     "ahmedberatozer/casmi26-v22-n1-challenger): proxy GLACIER scores are kept where ICEBERG has finite "
                     "scores and those rows are re-ranked jointly by ICEBERG and the proxy GLACIER in the final pass "
                     "(treatment only; the E004 control is unchanged)"
                     + (" (covered-only build: these rows use gl_fuse.rerank_multi([ice, gl]) as published, all others "
                        "stay covered-only)" if args.gl_covered_only else ""))
    if args.ours_gap_beta:
        notes.append(f"with the {args.ours_model} gap vote on, proxy GLACIER scores are kept only for N1 molecules with a "
                     "finite ICEBERG score (filtered before the GLACIER run), so N1 molecules without one keep the gap "
                     "vote; in the final pass a row without a finite ICEBERG score inside the 40-candidate window drops "
                     "the proxy and takes the same branch as without N1 (its PubChem and fused lists were already "
                     "re-ranked with the proxy, as in v22)")
    if args.n1_budget is not None:
        notes.append(f"N1 GLACIER budget {args.n1_budget} s instead of 1200 s")
    return notes


def patch_pc_cand_gate(nb: dict, args) -> str:
    """--pc-cand-gate (гейт pc465, sanpier V2): probe_one (V17_PATCH) и раннер пишут promotion_evidence по ключам списка;
    ячейка канала удаляет старый pc_lists.json и громко пишет ненулевой код раннера (канал по-прежнему терпит сбой, как
    E006); слияние решает продвижение по доказательствам текущего лидера (откат на старый гейт у молекулы без них),
    PC_CAND_GATE — в лог и run_manifest. Порог rel — тот же, что у старого гейта (E006 250.0 / --pc-rel). Вызывается после
    правки --pc-rel; каждая замена — ровно одно вхождение (иначе ошибка сборки). → заметка первой ячейки."""
    promo = float(250.0 if args.pc_rel is None else args.pc_rel)
    tail = PC_REL_OLD if args.pc_rel is None else PC_REL_NEW.format(rel=args.pc_rel)
    patch_literal(nb, PC_WRITE_OLD, PCG_PROBE_AT, PCG_PROBE)
    patch_literal(nb, PC_WRITE_OLD, PCG_RUNNER_AT, PCG_RUNNER)
    patch_cell(nb, PC_RUN_OLD, [(PCG_UNLINK_AT, PCG_UNLINK_AT + PCG_UNLINK), (PCG_RC_AT, PCG_RC_AT + PCG_RC)])
    patch_cell(nb, PCG_MERGE_MARK, [(PCG_FN_AT, PCG_FN + PCG_FN_AT),
                                    (fill(PCG_GATE_OLD, {"__TAIL__": tail}),
                                     PCG_GATE_NEW.replace("__REL__", repr(promo))),
                                    (PCG_STATS_AT, PCG_STATS_AT + fill(PCG_STATS, {"__REL__": repr(promo)})),
                                    (PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + PCG_MANIFEST_ADD)])
    return ("candidate-aware PubChem promotion (the pc465 gate of sanpier/pubchem-neural025-lb-0-466 V2, run 361467701; "
            "repeated in dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures V26): rank-1 promotion of the "
            "PubChem list is decided on the stored evidence of the candidate that leads it after the ICE/GLACIER re-rank "
            f"(its own S and popularity, its raw f·z margin over the best pool f·z; thresholds unchanged: S > 6 with pop "
            f">= 5, or margin > {promo:g}) instead of the channel-level leader; interleaving slots keep the channel "
            "margin; a molecule without valid evidence of its leader keeps the old gate (fallback as in "
            "hailonglv/casmi26-v16-candidate-aware-promotion; counts in the log and run_manifest.json); a stale "
            "pc_lists.json is removed before the runner and a non-zero runner exit is only logged (the channel stays "
            "failure-tolerant as in E006). The channel inputs here are E006's (FPNet pair A+B, one store, pop = log1p "
            "SID + log1p PMID with POP_LAM 0.25), not V2's (third FPNet fold0, store union, source / NP / LOTUS / synonym "
            "bonuses, POP_LAM 0.15), so V2's +0.001 is not expected to carry over")


def bench_ref(args) -> str:
    """Кернел --bench как ссылка kernel_sources: слаг без владельца — '<user>/<слаг>', '<owner>/<слаг>' — как есть."""
    return args.bench if "/" in args.bench else f"{args.user}/{args.bench}"


def e2nofp_ours_ref(args) -> str:
    """Кернел --e2-nofp-ours как ссылка kernel_sources (как bench_ref)."""
    return args.e2_nofp_ours if "/" in args.e2_nofp_ours else f"{args.user}/{args.e2_nofp_ours}"


def pc_e1_kernels(args) -> tuple[str, str]:
    """Кернелы слотов PubChem-канала --pc-e1: как заданы; с --holdout-models — оба слота из первого (его H)."""
    return (args.pc_e1[0], args.pc_e1[0]) if getattr(args, "holdout_models", False) else tuple(args.pc_e1)


def dump_sources() -> str:
    """__SOURCES__ дампа: исходники ячеек слияния сборщика (GL-COVERED, rank2) — base64(zlib): текст ячеек не повторяется
    в ноутбуке буквально (маркеры ячеек и проверки сборки ищут его по вхождению); дамп хранит их открытым текстом."""
    return repr({n: base64.b64encode(zlib.compress(s.encode(), 9)).decode()
                 for n, s in (("gl_covered_cell", GL_COVERED_CELL), ("e2rank2_cell", E2RANK2_CELL))})


def bench_engines(nb: dict, args) -> list[str]:
    """Движки сборки --bench с проверкой BENCH-HEALTH: Engine 2 всегда, OURS — если есть его ячейка, PubChem — при
    --pc-e1 (без канала PubChem выключен)."""
    has_ours = any(c["cell_type"] == "code" and "OURS_SRC = " in "".join(c["source"]) for c in nb["cells"])
    return ["engine2"] + (["ours"] if has_ours else []) + (["pubchem"] if args.pc_e1 else [])


def patch_bench(nb: dict, args) -> None:
    """--bench: маски бенчмарка в движках — Engine 2 (пул build_pool и выход раннера), OURS (внешний пул и счётчики
    раннера), PubChem-канал E006 при --pc-e1 (best_pool_fz раннера, pool_keys воркеров), Engine 1 при --e1-own (окна
    пула: _BenchPool в ячейке движка, сгенерированные ключи BASE — BENCH_E1_GEN); бюджет GLACIER — по размеру бенчмарка
    (ICE — в ячейке настройки); ячейка BENCH-HEALTH — сразу после ячейки каждого движка-подпроцесса (Engine 2 — после
    PSEUDO_ENG_FILL, её build вставит между), ячейка контроля — сразу после ячейки BASE. Каждая правка — по якорю (ровно
    одно вхождение, иначе AssertionError): встроенный чужой код не переписывается."""
    patch_literal(nb, "ENG_FILES = {", "def build_pool(", BENCH_E2_POOL)
    patch_literal(nb, "ENG_FILES = {", "E.find = _find", BENCH_E2_RUNNER)
    engines = bench_engines(nb, args)
    if "ours" in engines:
        patch_literal(nb, "OURS_SRC = ", BENCH_OURS_AT, BENCH_OURS)
    if args.pc_e1:
        patch_literal(nb, PC_RUN_OLD, "usage: python pc_runner.py", BENCH_PC_RUNNER)
        patch_literal(nb, PC_RUN_OLD, "_init_worker0 = init_worker", BENCH_PC_V17)
    if args.e1_own:
        patch_cell(nb, BENCH_E1_AT, [(BENCH_E1_AT, BENCH_E1_POOL)])
        patch_cell(nb, "POOLPOP_MU = 0.15", BENCH_E1_BASE)
    patch_cell(nb, BENCH_GL_AT, BENCH_GL)
    for name in engines:
        marker, call = BENCH_HEALTH[name]
        i_eng = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and marker in "".join(c["source"])]
        assert len(i_eng) == 1, ("BENCH: ячейка движка", name, i_eng)
        cell = BENCH_HEALTH_CELL.format(name=name, call=call)
        nb["cells"].insert(i_eng[0] + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                          "source": cell.splitlines(keepends=True)})
    i_base = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and BENCH_CHECK_AT in "".join(c["source"])]
    assert len(i_base) == 1, ("BENCH: ячейка BASE", i_base)
    nb["cells"].insert(i_base[0] + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                       "source": BENCH_CHECK_CELL.splitlines(keepends=True)})


def _bench_fail(msg: str) -> None:
    raise ValueError(f"--bench: {msg}")


def check_bench(nb: dict, meta: dict, args) -> None:
    """--bench: модели, не видевшие структур бенчмарка (нет S0 / S1 FPNet Engine 1 и PubChem-канала — ни кернела
    casmi-e1fpnet-s1, ни их файлов в коде; нет строк megayak — ни датасета, ни их файла в find()); ровно одна подмена COMP
    на бенчмарк (ячейка настройки, после бюджета ICE, до проверки входа и переключателя smoke); маски в каждом движке
    (Engine 2 — пул и выход раннера; OURS; PubChem-канал E006 при --pc-e1; Engine 1 при --e1-own); бюджет GLACIER — по
    размеру бенчмарка; BENCH-HEALTH сразу после каждого движка-подпроцесса (Engine 2 — после PSEUDO_ENG_FILL); ячейка
    контроля — сразу после BASE; дамп — до rank2, итоговый дамп — последней ячейкой (после rank2 и FILL), PSEUDO-IDENT —
    сразу после ячейки метрики. Иначе ValueError."""
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]

    def at(marker):
        return [i for i, s in cells if marker in s]

    def lits(i):
        return [n.value for n in ast.walk(ast.parse(dict(cells)[i])) if isinstance(n, ast.Constant)
                and isinstance(n.value, str)]

    def prev(i):
        return [j for j, _ in cells if j < i][-1:]
    leaky = [f.split("/")[-1] for f in PC_E1_MODELS]          # S0 и S1 видели весь train (research-provenance.md)
    text = [s for _, s in cells] + [v for i, _ in cells for v in lits(i)]
    bad = ([k for k in meta["kernel_sources"] if k.split("/")[-1] == PC_E1_KERNELS[1]]
           + [d for d in meta["dataset_sources"] if d == E2OWN_MEGAYAK]
           + [t for t in leaky + ["E.find('sim_rank_rows_nofp.npz')"] if any(t in s for s in text)])
    if bad:
        _bench_fail(f"модели, видевшие структуры бенчмарка (нужны --holdout-models / --e2-nofp-ours): {bad}")
    # ответы бенчмарка лежат в том же выходе кернела casmi-bench, что и его входы: ни одна строковая константа кода
    # (путь, шаблон find / glob) не должна их называть; комментарии не в счёт
    if any("bench_answers" in v for i, _ in cells for v in lits(i)):
        _bench_fail("ноутбук обращается к bench_answers.csv (ответы бенчмарка)")
    comp, pre, smoke = at(BENCH_COMP_MARK), at(PSEUDO_PRE_NEW), at("SMOKE switch")
    if [len(comp), len(pre), len(smoke)] != [1, 1, 1] or not comp[0] < pre[0] < smoke[0] or at(PSEUDO_COMP_NEW):
        _bench_fail(f"подмена COMP: бенчмарк {comp}, проверка входа {pre}, smoke {smoke}")
    setup = dict(cells)[comp[0]]
    if not 0 <= setup.find(BENCH_ICE_AT) < setup.find(BENCH_COMP_MARK) or len(at(BENCH_GL[0][1])) != 1:
        _bench_fail("бюджеты ICE / GLACIER не по размеру бенчмарка (ICE_BUDGET до блока BENCH, GL_BUDGET в ячейке ICE)")
    for name in bench_engines(nb, args):
        marker, call = BENCH_HEALTH[name]
        hc, eng = at(BENCH_HEALTH_CELL.format(name=name, call=call)), at(marker)
        host = prev(hc[0]) if len(hc) == 1 else []
        if name == "engine2" and host and dict(cells)[host[0]] == PSEUDO_ENG_FILL:
            host = prev(host[0])
        if len(hc) != 1 or len(eng) != 1 or host != eng:
            _bench_fail(f"BENCH-HEALTH {name} {hc} не сразу после ячейки движка {eng}")
    _, src = eng_sources(nb)
    if (BENCH_E2_POOL[0][1] not in src["casmi_engine.py"]
            or not all(new in src["eng_runner.py"] for _, new in BENCH_E2_RUNNER)):
        _bench_fail("нет маски в Engine 2 (build_pool / выход раннера)")
    ours = at("OURS_SRC = ")
    if ours and not any(BENCH_OURS[0][1] in v for v in lits(ours[0])):
        _bench_fail("нет маски в OURS")
    if args.pc_e1:
        pc = at(PC_RUN_OLD)
        if len(pc) != 1 or not all(any(new in v for v in lits(pc[0])) for _, new in BENCH_PC_RUNNER + BENCH_PC_V17):
            _bench_fail("нет маски в PubChem-канале (pc_runner / V17_PATCH)")
    if args.e1_own and (at(BENCH_E1_POOL) != at("E = Engine(L, P, tfp,") or len(at(BENCH_E1_POOL)) != 1
                        or at(BENCH_E1_BASE[0][1]) != at("POOLPOP_MU = 0.15")):
        _bench_fail("нет маски в ячейке движка Engine 1 или учёта сгенерированных в ячейке BASE")
    check = at(BENCH_CHECK_MARK)
    if len(check) != 1 or [i for i, _ in cells if i < check[0]][-1:] != at(BENCH_CHECK_AT):
        _bench_fail(f"ячейка контроля {check} не сразу после BASE {at(BENCH_CHECK_AT)}")
    dump, final, ident = at("# PSEUDO-DUMP (kratosyan)"), at("# PSEUDO-DUMP-FINAL (kratosyan)"), at(PSEUDO_IDENT_CELL)
    rank2, fill_ = at("E2RANK2 (kratosyan fork)"), at(FILL_GUARD_CELL)
    order = dump + rank2 + fill_ + final
    if (len(dump) != 1 or final != [cells[-1][0]] or order != sorted(order) or len(ident) != 1
            or [i for i, _ in cells if i < ident[0]][-1:] != at(PSEUDO_IDENT_AT)):
        _bench_fail(f"порядок дампов: дамп {dump}, rank2 {rank2}, FILL {fill_}, итоговый {final}, ячеек {cells[-1][0] + 1}; "
                    f"PSEUDO-IDENT {ident} после метрики {at(PSEUDO_IDENT_AT)}")


def patch_e2_nofp_ours(nb: dict, args) -> tuple[str, str]:
    """--e2-nofp-ours (с --e2-nofp): перед ячейкой Engine 2 — ячейка E2-NOFP-OURS (наши строки nofp-ранкера: ровно один
    файл, формат по заголовкам npz, строк megayak нет; путь — CASMI_E2_NOFP_OURS); в eng_runner — строки из переменной
    окружения (не find()), в casmi_engine — fit_rankers на _ours_rows; run_manifest — E2_NOFP_OURS_INFO. → (ядро, заметка)."""
    ref = e2nofp_ours_ref(args)
    patch_literal(nb, "ENG_FILES = {", "E.find('sim_rank_rows_nofp.npz')", E2NOFP_OURS_RUNNER)
    patch_literal(nb, "ENG_FILES = {", "def fit_pv_rankers(", E2NOFP_OURS_ENGINE)
    cell = fill(E2NOFP_OURS_CELL, {"__KERNEL__": repr(ref), "__ROWS__": repr(E2NOFP_OURS_ROWS),
                                   "__DROPPED__": repr(E2NOFP_OURS_DROPPED), "__FIND_NAMES__": repr(e2own_find_names())})
    assert cell.startswith(E2NOFP_OURS_MARK)
    i_eng = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    nb["cells"].insert(i_eng, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                               "source": cell.splitlines(keepends=True)})
    patch_cell(nb, PC_OURS_MANIFEST_AT, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + E2NOFP_OURS_MANIFEST_ADD)])
    return ref, (f"engine 2's nofp ranker trained on our simulated rows sim_rank_rows_nofp_ours.npz ({ref}; queries outside "
                 "our validation splits) instead of megayak's rows (their queries include all np-examples structures)")


def check_e2_nofp_ours(nb: dict, ref: str) -> None:
    """--e2-nofp-ours: ровно одна ячейка E2-NOFP-OURS, перед Engine 2, и только она задаёт CASMI_E2_NOFP_OURS; её кернел —
    ref; eng_runner передаёт E.main строки nofp из переменной окружения (не find()), единственный fit_* движка —
    fit_rankers на _ours_rows(…, 'sim_rank_rows_nofp_ours.npz'). Иначе ValueError."""
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    hosts = [i for i, s in cells if s.startswith(E2NOFP_OURS_MARK)]
    setters = [i for i, s in cells for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Assign)
               and any(ast.unparse(t) == f"os.environ[{E2NOFP_OURS_ENV!r}]" for t in n.targets)]
    eng = [i for i, s in cells if "ENG_FILES = {" in s]
    if len(hosts) != 1 or setters != hosts or len(eng) != 1 or not hosts[0] < eng[0]:
        raise ValueError(f"--e2-nofp-ours: ячейка E2-NOFP-OURS {hosts}, CASMI_E2_NOFP_OURS задают {setters}, Engine 2 {eng}")
    got = [ast.literal_eval(n.value) for n in ast.parse(dict(cells)[hosts[0]]).body if isinstance(n, ast.Assign)
           and ast.unparse(n.targets[0]) == "(E2_NOFP_OURS_KERNEL, E2_NOFP_OURS_ROWS, E2_NOFP_OURS_DROPPED)"]
    if got != [(ref, E2NOFP_OURS_ROWS, E2NOFP_OURS_DROPPED)]:
        raise ValueError(f"--e2-nofp-ours: ячейка ищет {got}, ожидалось {(ref, E2NOFP_OURS_ROWS, E2NOFP_OURS_DROPPED)}")
    _, src = eng_sources(nb)
    mains = [n for n in ast.walk(ast.parse(src["eng_runner.py"])) if isinstance(n, ast.Call) and ast.unparse(n.func) == "E.main"]
    main_args = [ast.unparse(a) for a in mains[0].args[3:6]] if len(mains) == 1 else None
    calls = [ast.unparse(n) for n in ast.walk(ast.parse(src["casmi_engine.py"])) if isinstance(n, ast.Call)
             and ast.unparse(n.func) in ("fit_rankers", "fit_pv_rankers", "fit_lambda_rankers")]
    if (main_args != [f"os.environ[{E2NOFP_OURS_ENV!r}]", "None", "fp_models"]
            or calls != ["fit_rankers(_ours_rows(our_rank_path, 'sim_rank_rows_nofp_ours.npz'))"]):
        raise ValueError(f"--e2-nofp-ours: Engine 2 обучает nofp-ранкер не на наших строках: E.main(…{main_args}…), {calls}")


def patch_e2_nofp_bal(nb: dict, args) -> str:
    """--e2-nofp-bal (с --e2-nofp-ours): fit_rankers встроенного casmi_engine.py — веса классов с долей класса 1 = wA
    (mono — ещё монотонность по сходству с библиотекой и 500 итераций без ранней остановки). → заметка."""
    mono = args.e2_nofp_bal == "mono"
    patch_literal(nb, "ENG_FILES = {", "def fit_pv_rankers(",
                  [(E2NOFP_BAL_OLD, E2NOFP_BAL_NEW.replace("__MONO__", repr(mono)))])
    return ("engine 2's nofp ranker with class weights balanced so that class-1 rows carry the W_A share (our rows: 391 "
            "class-1 vs 2400 class-2 groups)" + ("; monotone in library similarity, 500 iterations without early "
                                                 "stopping" if mono else ""))


def e2banks_ref(args) -> str:
    """Кернел --e2-banks как ссылка kernel_sources (как e2nofp_ours_ref)."""
    return args.e2_banks if "/" in args.e2_banks else f"{args.user}/{args.e2_banks}"


def e2banks_rows_error(rows_ref: str, banks_ref: str, root: Path | None = None) -> str | None:
    """--e2-banks: allowlist кернела строк nofp rows_ref ('<owner>/<слаг>') — посчитаны ли строки на банках banks_ref.
    Есть локальная папка этого кернела (root/<слаг>, по умолчанию artifacts/kaggle; id в kernel-metadata.json = rows_ref)
    — константа BANKS её run.py (её пишет только prepare_kaggle_e2rows.py --banks, кернел сборки строк) = banks_ref;
    папки нет — слаг кончается на E2BANKS_ROWS_SUFFIX (так называются строки на наших банках). → текст ошибки или None.
    В рантайме то же сверяет ячейка E2-BANKS (e2rows_banks.json кернела строк: banks_key банков)."""
    d = (Path(root) if root is not None else config.artifacts_dir() / "kaggle") / rows_ref.split("/")[-1]
    try:
        kid = json.loads((d / "kernel-metadata.json").read_text()).get("id")
        run = (d / "run.py").read_text()
    except (OSError, ValueError, AttributeError):
        kid = run = None
    if kid == rows_ref and run is not None:
        try:
            banks = [ast.literal_eval(n.value) for n in ast.parse(run).body if isinstance(n, ast.Assign)
                     and [ast.unparse(t) for t in n.targets] == ["BANKS"]]
        except (SyntaxError, ValueError) as e:
            return f"не разобрать {d / 'run.py'}: {e!r}"
        if not banks:
            return (f"кернел строк собран без --banks (в {d / 'run.py'} нет BANKS) — строки на банках prvsiyan / "
                    "sergiomalv")
        if banks != [banks_ref]:
            return f"строки посчитаны на банках {banks[0]} ({d / 'run.py'}), а ноутбук подключает {banks_ref}"
        return None
    if not rows_ref.split("/")[-1].endswith(E2BANKS_ROWS_SUFFIX):
        return (f"нет локальной папки кернела строк {d} с id {rows_ref}, и слаг не *{E2BANKS_ROWS_SUFFIX}: не видно, что "
                "строки посчитаны на наших банках")
    return None


def patch_e2_banks(nb: dict, args) -> tuple[str, str]:
    """--e2-banks: описание кандидатов в яч. «## 3. Engine 2», ячейка E2-BANKS перед Engine 2 (после E2-NOFP-OURS),
    run_manifest — E2_BANKS_INFO. Код Engine 2 не меняется. → (ядро, заметка)."""
    ref = e2banks_ref(args)
    patch_cell(nb, BIO_DOC_OLD, [(BIO_DOC_OLD, E2BANKS_DOC.replace("__KERNEL__", ref))])
    cell = fill(E2BANKS_CELL, {"__KERNEL__": repr(ref), "__DROPPED__": repr(E2BANKS_DROPPED_DIRS),
                               "__FILES__": repr(E2BANKS_FILES), "__NBITS__": repr(E2BANKS_NBITS),
                               "__MANIFEST__": repr(EB.MANIFEST), "__BANKS_KEY__": BK.BANKS_KEY_SRC.strip("\n"),
                               "__FIND_NAMES__": repr(tuple(n for n in e2own_find_names() if n not in E2BANKS_FILES))})
    assert cell.startswith(E2BANKS_MARK)
    i_eng = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    nb["cells"].insert(i_eng, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                               "source": cell.splitlines(keepends=True)})
    patch_cell(nb, PC_OURS_MANIFEST_AT, [(PC_OURS_MANIFEST_AT, PC_OURS_MANIFEST_AT + E2BANKS_MANIFEST_ADD)])
    return ref, (f"engine 2's candidate banks (COCONUT coco_* with fp_bits, ChEBI/LIPID MAPS bio_*) from our kernel {ref} "
                 f"(official COCONUT 2026-09, ChEBI rel255 and LIPID MAPS LMSD files, our builder scripts/build_e2_banks.py) instead of "
                 f"{E2BANKS_DROP[0]} and {E2BANKS_DROP[2]} (engine code unchanged)")


def check_e2_banks(nb: dict, meta: dict, ref: str) -> None:
    """--e2-banks: ровно одна ячейка E2-BANKS между E2-NOFP-OURS и Engine 2, её константы — (ref, …); ячейки BIO-SRC нет;
    Engine 2 читает банки только через find() (якоря build_pool / BIO-блока / pool_fps и подмена fp_bits в eng_runner
    на месте); сторонних банков нет в dataset_sources, ref — в kernel_sources. Иначе ValueError."""
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    hosts = [i for i, s in cells if s.startswith(E2BANKS_MARK)]
    nofp = [i for i, s in cells if s.startswith(E2NOFP_OURS_MARK)]
    eng = [i for i, s in cells if "ENG_FILES = {" in s]
    if len(hosts) != 1 or len(nofp) != 1 or len(eng) != 1 or not nofp[0] < hosts[0] < eng[0]:
        raise ValueError(f"--e2-banks: ячейка E2-BANKS {hosts}, E2-NOFP-OURS {nofp}, Engine 2 {eng} — нужен порядок "
                         "E2-NOFP-OURS < E2-BANKS < Engine 2, по одной")
    want = (ref, E2BANKS_DROPPED_DIRS, E2BANKS_FILES, E2BANKS_NBITS)
    got = [ast.literal_eval(n.value) for n in ast.parse(dict(cells)[hosts[0]]).body if isinstance(n, ast.Assign)
           and ast.unparse(n.targets[0]) == "(E2_BANKS_KERNEL, E2_BANKS_DROPPED, E2_BANKS_FILES, E2_BANKS_NBITS)"]
    if got != [want]:
        raise ValueError(f"--e2-banks: ячейка ищет {got}, ожидалось {want}")
    bio = [i for i, s in cells if s.startswith("# BIO-SRC (kratosyan)")]
    if bio:
        raise ValueError(f"--e2-banks: в ноутбуке ячейка BIO-SRC {bio} (ChEBI / LIPID MAPS — тоже из наших банков)")
    _, src = eng_sources(nb)
    lost = [a[:40] for a in E2BANKS_ENGINE_ANCHORS if a not in src["casmi_engine.py"]]
    if lost or E2BANKS_RUNNER_ANCHOR not in src["eng_runner.py"]:
        raise ValueError(f"--e2-banks: Engine 2 читает банки не через find(): нет якорей движка {lost} или подмены fp_bits "
                         f"в eng_runner ({E2BANKS_RUNNER_ANCHOR in src['eng_runner.py']})")
    third = sorted(set(meta["dataset_sources"]) & set(E2BANKS_DROP))
    if third:
        raise ValueError(f"--e2-banks: подключены сторонние банки Engine 2: {third}")
    if ref not in meta["kernel_sources"]:
        raise ValueError(f"--e2-banks: кернела банков {ref} нет в kernel_sources {meta['kernel_sources']}")


# --provenance (PROVENANCE, kratosyan; база A0 / B0, EXPERIMENTS §54): меняется только markdown-ячейка 0. Три устаревшие фразы
# заменяются (лицензии N1 и pc465 сверены на страницах ноутбуков 25.10, EXPERIMENTS.md:1252; версии входов), в конец
# добавляется раздел со всеми входами kernel-metadata из scripts/inputs_provenance.json. Версии и даты в JSON —
# scripts/kg_provenance.py (снимок и ворота перед push): Kaggle монтирует входы без версии. Код нашей команды приватен, поэтому
# в разделе нет слова public (compliance-2026-10-23.md:84; хост 748882/3545819 Q3: приложить код изменений таблиц кандидатов).
PROVENANCE_JSON = config.PROJECT_ROOT / "scripts" / "inputs_provenance.json"
PROV_HEAD = "## Inputs: versions, dates and provenance"
PROV_OUR_CODE = "our code (private; publication planned by 30.11)"
PROV_INTRO = """Every input attached to this notebook, with its version and date as read from Kaggle on __DATE__ (Kaggle mounts
datasets and notebook outputs without a version, so the check before the push requires exactly these versions; for a
notebook output the date is its run). ahmedberatozer's files are also sha256-pinned, see above. Where a candidate table
differs from its original download, the code that made it is named;
"__OUR__" is code of this team that is not published yet.
The markdown cells headed E004 and E006 below are inherited verbatim and describe the source notebook, not this fork,
whose code and inputs differ as listed above.

"""
PROV_FIXES = (
    ("; mounted without versions)", "; versions in the inputs list below)"),
    ("""- Licences of the N1 sources: seyitkaangunes, ahmedberatozer (v15, v22) and flexonafft declare no licence for their
  own additions (seyitkaangunes and flexonafft: upstream code and datasets keep their own licences). Their inherited E006
  credits cell says that the source notebook declares Apache-2.0; public Kaggle notebooks default to Apache-2.0 (not yet
  confirmed on the notebook pages).""",
     """- Licences of the N1 sources: the notebook pages of seyitkaangunes, ahmedberatozer (v15, v22) and flexonafft (v47)
  state "released under the Apache 2.0 open source license" (checked 2026-10-25); upstream code and datasets keep their
  own licences."""),
    ("""They
  declare no licence for these additions; public Kaggle notebooks default to Apache-2.0 (not yet confirmed on the
  notebook pages).""",
     """Their
  notebook pages state "released under the Apache 2.0 open source license" (checked 2026-10-25)."""),
    ("""(code under
  Apache-2.0; their credit cells are kept below)""",
     """(the pages of their notebooks state "released under the Apache 2.0 open source license", checked 2026-10-25
  for seyitkaangunes and 2026-11-04 for the others and for canqiang; the credit cell kept below names only some of them)"""),
    ("published 2026-10-19", "version 2 of 2026-10-19"),
    ("build_coconut.py (Apache-2.0)", "build_coconut.py (Apache-2.0 by the NOTICE there, checked 2026-11-04)"),
    ("LIPID MAPS (CC BY 4.0), PubChem;",
     "LIPID MAPS (CC BY 4.0), PubChem, PubChemLite (annotation columns of `casmi26-v2-pool`; CC BY 4.0 on its Zenodo "
     "record, checked 2026-11-04);"))
PROV_FIXES_HIS = (("""We have not re-run
  that code.""", """The files used here are his; we re-ran part of
  that code separately (c12-R, output of our notebook `casmi-c12r-v4b`), and this build does not use that output."""),)
PROV_FIXES_OWN = (("patched only for paths", "patched for paths"),)
PROV_FORBIDDEN = ("not yet confirmed", "mounted without versions", "declare no licence", "[?]", "[to fill]",
                  "We have not re-run", "their credit cells are kept", "patched only for paths")


def prov_fixes(v4b_own: bool) -> tuple:
    return PROV_FIXES + (PROV_FIXES_OWN if v4b_own else PROV_FIXES_HIS)


def _fixed(s: str, pairs) -> str:
    """s после замен pairs, которые в нём есть: проверки текста ячейки 0 сверяют его таким, каким он стал после PROV_FIXES."""
    for old, new in pairs:
        s = s.replace(old, new)
    return s


def provenance_inputs() -> dict:
    return json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))


def prov_refs(meta: dict) -> list[str]:
    return meta["competition_sources"] + meta["dataset_sources"] + meta["kernel_sources"]


def _prov_missing(meta: dict, prov: dict) -> list[str]:
    return [r for r in prov_refs(meta) if r not in prov["inputs"]]


def provenance_md(meta: dict, prov: dict, v4b_own: bool = False) -> str:
    """Раздел ячейки 0: по строке на каждый вход метаданных, в их порядке; вариант текста text_v4b_own — для --v4b-own."""
    miss = _prov_missing(meta, prov)
    if miss:
        raise ValueError(f"--provenance: нет в {PROVENANCE_JSON.name}: {miss}")
    out = [f"\n{PROV_HEAD}\n\n", PROV_INTRO.replace("__DATE__", prov["snapshot_utc"]).replace("__OUR__", PROV_OUR_CODE)]
    for r in prov_refs(meta):
        e = prov["inputs"][r]
        text = e.get("text_v4b_own", e["text"]) if v4b_own else e["text"]
        when = "" if e["version"] is None else (f", version {e['version']}, " + ("run " if e["kind"] == "kernel" else "")
                                                + f"{e['date_utc']} UTC")
        out.append(f"- `{r}` ({e['kind']}{when}): {text}.\n")
    return "".join(out)


def check_provenance(nb: dict, meta: dict, prov: dict) -> None:
    """--provenance: у каждого входа метаданных — запись в JSON и ровно одна строка раздела, других строк нет; в ячейке 0 нет
    PROV_FORBIDDEN; наш код не назван public: слова public нет во всём разделе и рядом с «our» в остальном тексте; запись
    нашего входа, упоминающая код, называет его PROV_OUR_CODE. Иначе ValueError."""
    head = "".join(nb["cells"][0]["source"]) if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown" else ""
    miss = _prov_missing(meta, prov)
    bad = [f"нет в {PROVENANCE_JSON.name}: {miss}"] if miss else []
    bad += [f"в ячейке 0 осталось {x!r}" for x in PROV_FORBIDDEN if x in head]
    if head.count(PROV_HEAD) != 1:
        bad.append(f"раздел {PROV_HEAD!r} в ячейке 0 не один")
    body, sec = (head.split(PROV_HEAD, 1) + [""])[:2]
    refs, user = prov_refs(meta), meta["id"].split("/")[0]
    bad += [f"строк входа {r} ≠ 1" for r in refs if sec.count(f"\n- `{r}` (") != 1]
    if sec.count("\n- `") != len(refs):
        bad.append(f"строк раздела {sec.count(chr(10) + '- `')} ≠ {len(refs)} входов")
    if re.search(r"\bpublic\b", sec, re.I):
        bad.append("в разделе входов есть слово public")
    if re.search(r"\bour\b[^.;\n]{0,80}\bpublic\b", body, re.I):
        bad.append("наш код назван public")
    if PROV_OUR_CODE not in sec:
        bad.append(f"в разделе нет {PROV_OUR_CODE!r}")
    for r in refs:
        line = next((x for x in sec.split("\n") if x.startswith(f"- `{r}` (")), "")
        if r.startswith(f"{user}/") and re.search(r"\bcode\b|scripts/", line) and PROV_OUR_CODE not in line:
            bad.append(f"{r}: код назван не как {PROV_OUR_CODE!r}")
    if bad:
        raise ValueError(f"--provenance: {bad}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--src", required=True, help="скачанный .ipynb E006 (canqiang)")
    ap.add_argument("--src-meta", required=True, help="его kernel-metadata.json (датасеты)")
    ap.add_argument("--join-src", default=None, help="скачанный .ipynb huseyinemreaksoy с pc_join.py (для --join-n)")
    ap.add_argument("--join-n", type=int, default=0, help="PubChem join: сколько кандидатов входит в движок v1 (0 — выкл.)")
    ap.add_argument("--join-max-lib", type=float, default=0.7, help="инъекция только при lib_max < порога")
    ap.add_argument("--pairtail", action="store_true", help="третий ранкер Engine 2 (PairTail, вес 0.15, топ-1 закреплён)")
    ap.add_argument("--ours-gap-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у молекул без GLACIER и ICE (вес; без флага — выкл.)")
    ap.add_argument("--ours-all-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у всех молекул (вес; без флага — выкл.)")
    ap.add_argument("--ours-nogl-beta", type=float, default=None,
                    help="наш A4P третьим голосом слияния у молекул без GLACIER — пустые и только ICEBERG (вес)")
    ap.add_argument("--ours-model", default="A4P", help="наша LTR-модель для голоса OURS (A4G3 — из выхода этапа обучения)")
    ap.add_argument("--ours-kernel", default=None,
                    help="выход кернела с моделью --ours-model (kernel_sources; например casmi-train-a4ptrain для A4R): "
                         "подключается его папка models/")
    ap.add_argument("--msnet-lam", type=float, default=None,
                    help="вес MSNet рядом с GLACIER в перестановке групп одной формулы (без флага — выкл.)")
    ap.add_argument("--zoli-gap-beta", type=float, default=None,
                    help="список V7 zoli800 (без GLACIER) голосом слияния у молекул без GLACIER и ICE (вес; с --ours-gap-beta)")
    ap.add_argument("--e2rank2", action="store_true",
                    help="топ-1 Engine 2 вторым, если он не совпадает с итоговым первым (antriksharya e006-e2rank2)")
    ap.add_argument("--pc-rel", type=float, default=None,
                    help="порог rel в правиле продвижения PubChem (E006: 250; seyitkaangunes 0.446: 150)")
    ap.add_argument("--pseudo", default=None, help="датасет с pseudo_test.parquet (псевдотест H9): прогон на нём + дамп")
    ap.add_argument("--clean", action="store_true",
                    help="чистая сборка: allowlist датасетов, без весов без кода обучения (нужны --no-e1 --e2-nofp)")
    ap.add_argument("--no-e1", action="store_true", help="без Engine 1 (v4n): BASE из нашего A4P или RRF(A4P, Engine 2)")
    ap.add_argument("--base-src", choices=["ours", "rrf"], default=None,
                    help="BASE при --no-e1: ours — наш список (по умолчанию; устроен как E006), rrf — RRF(OURS 1.0, "
                         "Engine 2 0.6) по ключу метрики (Engine 2 голосует дважды — только для сравнения)")
    ap.add_argument("--e2-nofp", action="store_true",
                    help="Engine 2 без FP-моделей и pv-ранкера prvsiyan: только nofp-ранкер, без PairTail")
    ap.add_argument("--drop-unused", action="store_true",
                    help="с --e2-nofp: отключить подключённые, но не читаемые датасеты (" + ", ".join(UNUSED_DROP) + ")")
    ap.add_argument("--pc-ours", action="store_true",
                    help="PubChem-канал на нашей FPNet (WP4) вместо FPNet A+B; отключает casmi26-v3-models и "
                         "casmi26-pubchem-tier (хранилище — зеркало dmitriigluzdov)")
    ap.add_argument("--pc-calib", default=None,
                    help="с --pc-ours: pc_calib.json (python -m casmi.pubchem_channel calibrate по псевдотесту) — "
                         "встроить; "
                         "пороги — гейт, под который она подобрана (без неё — предварительные PC_OURS_REL_TH/PROMO)")
    ap.add_argument("--pc-rel-th", type=float, default=None,
                    help="с --pc-ours: REL_TH гейта (агрессивные слоты) в шкале нашего канала (E006: 600)")
    ap.add_argument("--pc-taut-top", type=int, default=0,
                    help="с --pc-ours: f·z по каноничному таутомеру у N лучших (раннер --taut-top; 0 — сырые биты)")
    ap.add_argument("--gl-covered-only", choices=["final", "all"], default=None,
                    help="шаг 0 комбинатора изомеров: перестановка групп формулы по GLACIER / запасному ICEBERG "
                         "двигает только членов со скором (final — финальное слияние; all — ещё уровень BASE, "
                         "не реализован)")
    ap.add_argument("--own-gl", action="store_true",
                    help="GLACIER на своём раннере kratosyan/casmi-glr (пины — scripts/glr_release.json) с нашим "
                         "экспортом официального чекпойнта (кернел <user>/casmi-glacier-ckpt); casmi26-glacier не "
                         "подключается (docs/own-glacier-runner.md)")
    ap.add_argument("--own-ice", action="store_true",
                    help="ICEBERG на своём раннере kratosyan/casmi-icr (пины — scripts/icr_release.json) с нашим "
                         "экспортом официальных чекпойнтов (кернел <user>/casmi-iceberg-ckpt) и колёсами site "
                         "(--ice-wheels); casmi26-iceberg не подключается (docs/icr-design.md §4); только с --own-gl")
    ap.add_argument("--ice-wheels", choices=OWN_ICE_WHEELS, default=None,
                    help="с --own-ice: колёса site симулятора — simwheels (по умолчанию: выход кернела "
                         "<user>/casmi-sim-wheels, пины scripts/simwheels_release.json) или iceberg (вариант B без PyPI: "
                         "casmi26-iceberg подключён только ради пяти колёс, sha256 запинены)")
    ap.add_argument("--pin-ahmed-sha", action="store_true",
                    help="с --own-ice: в ячейке настройки до первого чтения входов каждый файл пяти датасетов "
                         "ahmedberatozer сверяется (множество файлов, размер, sha256) с пинами scripts/ahmed_sha.json "
                         "(кернел <user>/casmi-ahmed-sha, prepare_kaggle_ahmedsha.py); в атрибуции — код обучения "
                         "casmi26-training-code (docs/icr-design.md §4.4)")
    ap.add_argument("--e1-det", action="store_true",
                    help="Engine 1 (casmi.engine ahmed): при равенстве аддуктов полярности объединённый спектр берёт "
                         "первый максимум в порядке строк — модуль пересобирается в памяти в ячейке E1 до создания "
                         "Engine (выбор через set зависел от хеш-сида процесса ядра); файлы датасета не меняются")
    ap.add_argument("--v4b-own", action="store_true",
                    help="c12-R шаг 5 (docs/c12r-runbook.md §3.10): Engine 1 на D' и R1 (и своих ресурсах семейств) из "
                         "выхода нашего кернела <user>/casmi-c12r-v4b вместо fe_D и ranker_v4b ahmed; их файлы не "
                         "открываются (сторож addaudithook) и удалены из пинов AHMED-SHA; требует --pin-ahmed-sha")
    ap.add_argument("--e1-mix", default=None, metavar="SPEC",
                    help="диагностика c21 (EXPERIMENTS §52): Engine 1 ahmed с заменой части его артефактов на c12-R — "
                         "«res=A|O,d=D|Dp,ranker=v4b|R0|R1» (по умолчанию A, D, v4b = c19): ресурсы семейств и fe_Dp.pt / "
                         "ranker_R1.pkl — из <user>/casmi-c12r-v4b (k9), ranker_R0.pkl — из <user>/casmi-c12r-rank-a-r "
                         "(k8a-r); требует --pin-ahmed-sha, несовместим с --v4b-own")
    ap.add_argument("--provenance", action="store_true",
                    help="база A0 / B0 (EXPERIMENTS §54): только ячейка 0 — лицензии N1 и pc465 по страницам ноутбуков, раздел "
                         "с версией, датой и происхождением каждого входа из scripts/inputs_provenance.json; кодовые ячейки "
                         "и метаданные те же; требует --pin-ahmed-sha --n1a --n1-joint --pc-cand-gate, несовместим с --e1-mix")
    ap.add_argument("--fill-empty-ours", action="store_true",
                    help="шаг 0: молекула без Engine 2 и без настоящих кандидатов (только 'CCO') получает OURS[:25]")
    ap.add_argument("--pc-e1", nargs="*", default=None, metavar="KERNEL",
                    help="PubChem-канал E006 как есть на нашей паре FPNet (план B WP4): два кернела — выход первого даёт "
                         f"{PC_E1_MODELS[0]}, второго — {PC_E1_MODELS[1]} (без значений: {' '.join(PC_E1_KERNELS)}); "
                         "код casmi — MIT-порт <user>/casmi-e1fpnet-code; casmi26-v3-models отключается")
    ap.add_argument("--bio-src", choices=sorted(BIO_DATASETS) + ["none"], default=None,
                    help="ChEBI / LIPID MAPS для пула Engine 2 (без флага — prvsiyan, как в E006; с --clean явно — только "
                         "sergiomalv или none)")
    ap.add_argument("--robust", action="store_true",
                    help="PYTHONHASHSEED=0, rank2 в try/except с возвратом выхода E006, детерминированный аддукт "
                         "объединённого спектра во встроенном коде")
    ap.add_argument("--e1-own", nargs="*", default=None, metavar="KERNEL",
                    help="Engine 1 как E1-lite на наших весах (WP7): два кернела — выход первого даёт банк FPNet "
                         f"{E1_OWN_FILES[0]}, второго — ранкер {E1_OWN_FILES[1]} (без значений: "
                         f"{' '.join(E1_OWN_KERNELS)}); код движка — MIT-порт <user>/{PC_E1_CODE}; без V1FE, семейств "
                         "fe_v4, fe_A/B/D, fragnet и приоров derivation; несовместим с --no-e1")
    ap.add_argument("--e1-bank", default=None, metavar="S0[,S1][,H]",
                    help="банк FPNet E1-lite из наших моделей (логиты усредняются): S0 первой, ещё S1 (второй кернел "
                         "--pc-e1, по умолчанию casmi-e1fpnet-s1) и/или H (H/holdout_H.pt кернела слота S0); без флага / "
                         "'S0' — один S0, сборка прежняя")
    ap.add_argument("--e1-rank-kernel", nargs="+", default=None, metavar="KERNEL",
                    help="ранкер E1-lite из выхода другого нашего кернела: KERNEL [FILE] (FILE — путь pickle в выходе; "
                         f"для {', '.join(f'{k} — {f}' for k, f in E1_RANK_FILES.items())} можно не указывать)")
    ap.add_argument("--e2-depth", type=int, default=None, metavar="N",
                    help="max_depth HGB-ранкеров Engine 2 (RANK.GBM и CFG.GBM; E006 — 6, dmitriigluzdov v51 — 7)")
    ap.add_argument("--e2-own-fp", nargs="*", default=None, metavar="KERNEL",
                    help="Engine 2 на НАШИХ FPNet и строках ранкеров (WP8): FP_KERNEL ROWS_KERNEL (без значений: "
                         f"{' '.join(E2OWN_KERNELS)}); выход первого — {' + '.join(E2OWN_MODELS['ours'])} (у "
                         f"{E2OWN_LONG_SLUG}* — {' + '.join(E2OWN_MODELS['long'])}), второго — "
                         f"{', '.join(r[1] for r in E2OWN_ROWS)}; кернел сокомандника — '<owner>/<слаг>' (владелец — "
                         f"из {', '.join(E2OWN_TEAM)}); семейство FPNet рантайма = семейству holdout-FPNet строк "
                         f"({', '.join(f'{k}: {v}' for k, v in E2OWN_ROWS_FAMILY.items())}); FPNet и "
                         "строки prvsiyan, строки megayak отключаются; несовместим с --e2-nofp, с --clean разрешает "
                         "--pairtail (на наших строках)")
    ap.add_argument("--bench", default=None, metavar="KERNEL",
                    help="прогон на офлайн-бенчмарке (docs/benchmark-plan.md, K1–K3): выход CPU-кернела KERNEL "
                         "(scripts/prepare_kaggle_bench.py; слаг или '<owner>/<слаг>') вместо теста, train.parquet без "
                         "структур бенчмарка, маски пулов c2b / c3 в каждом движке, дамп; только с --clean, не с --pseudo "
                         "и --pc-ours")
    ap.add_argument("--holdout-models", action="store_true",
                    help=f"банк Engine 1 — только H ({HOLDOUT_FILE} первого кернела --e1-own), PubChem-канал — H в обоих "
                         "слотах (первый кернел --pc-e1): S0 и S1 видели весь train; только с --e1-own и --pc-e1, не с "
                         "--e1-bank")
    ap.add_argument("--e2-nofp-ours", nargs="?", const=E2NOFP_OURS_KERNEL, default=None, metavar="KERNEL",
                    help="с --e2-nofp: nofp-ранкер Engine 2 на наших строках sim_rank_rows_nofp_ours.npz выхода KERNEL "
                         f"(по умолчанию {E2NOFP_OURS_KERNEL}) вместо строк megayak (датасет отключается)")
    ap.add_argument("--e2-nofp-bal", nargs="?", const="mono", default=None, choices=E2NOFP_BAL_MODES,
                    help="с --e2-nofp-ours: веса классов nofp-ранкера с долей класса 1 = W_A при любом соотношении групп "
                         "(наши строки: 391 / 2400); mono (по умолчанию) — ещё монотонность по сходству с библиотекой "
                         "и 500 итераций без ранней остановки, plain — только веса")
    ap.add_argument("--e2-banks", nargs="?", const=E2BANKS_KERNEL, default=None, metavar="KERNEL",
                    help="с --e2-nofp и --e2-nofp-ours: банки кандидатов Engine 2 (COCONUT coco_* + fp_bits, ChEBI / "
                         "LIPID MAPS bio_*) — выход нашего кернела KERNEL (scripts/prepare_kaggle_banks.py; по умолчанию "
                         f"{E2BANKS_KERNEL}) вместо {', '.join(E2BANKS_DROP)} (датасеты отключаются); строки nofp — "
                         "посчитанные на этих банках (BANKS в run.py локальной папки кернела строк или слаг "
                         f"*{E2BANKS_ROWS_SUFFIX}; не " + ", ".join(E2BANKS_OLD_ROWS) + ")")
    ap.add_argument("--ice-budget", type=int, default=None, metavar="S",
                    help="бюджет ICE на скрытом тесте, с (E006: 5400): прогон ~1.5–3 ч из 9 — потолок можно поднять, "
                         "чтобы покрытие ICE не зависело от скорости машины (m10a 0.384 после медленного коммита)")
    ap.add_argument("--gl-budget", type=int, default=None, metavar="S", help="бюджет GLACIER, с (E006: 4000)")
    ap.add_argument("--n1a", nargs="?", const=str(N1A_SRC_DEFAULT), default=None, metavar="IPYNB",
                    help="N1A: прокси-GLACIER для молекул без [M+H]+ (блок seyitkaangunes / ahmedberatozer v15 из "
                         f"скачанного .ipynb; по умолчанию {N1A_SRC_DEFAULT.relative_to(config.PROJECT_ROOT)})")
    ap.add_argument("--n1-joint", action="store_true",
                    help="N1-челленджер flexonafft v47 (ahmedberatozer v22): N1_COMPLEMENT=False + совместно ICE и прокси-GL "
                         "в финале")
    ap.add_argument("--n1-budget", type=int, default=None, metavar="S", help="бюджет драйвера N1 на скоринге, с (v15: 1200)")
    ap.add_argument("--pc-cand-gate", action="store_true",
                    help="гейт pc465 (sanpier pubchem-neural025-lb-0-466 V2; dmitriigluzdov V26): продвижение PubChem на "
                         "1-е место — по доказательствам лидера списка после ICE/GL (S, pop, сырое f·z против пула), слоты "
                         "— по rel канала; молекула без доказательств — старый гейт; только канал E006 (c-линия, --pc-e1)")
    ap.add_argument("--dump-keys", choices=PSEUDO_DUMP_KEYS, default=None,
                    help="ключи SMILES дампа --pseudo / --bench: offline (по умолчанию: в ядре только даровые, прочие — "
                         "scripts/pseudo_keys.py) или kernel (все в ядре, медленно)")
    ap.add_argument("--docker-image", default=GOOD_IMAGE)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    args.e1_rank_file = E1_OWN_FILES[1]
    if (args.e1_bank is not None or args.e1_rank_kernel is not None) and args.e1_own is None:
        ap.error("--e1-bank и --e1-rank-kernel — только с --e1-own (банк и ранкер E1-lite)")
    if args.e1_own is not None:
        explicit = list(args.e1_own)
        if not args.e1_own:
            args.e1_own = list(E1_OWN_KERNELS)
        if len(args.e1_own) != 2 or any("/" in k or not k for k in args.e1_own):
            ap.error("--e1-own: два слага наших кернелов без '<user>/' (выходы с банком S0 и ранкером E1-lite) или ничего — "
                     + " ".join(E1_OWN_KERNELS))
        if args.no_e1:
            ap.error("--e1-own и --no-e1: Engine 1 либо E1-lite на наших весах, либо выключен")
        if args.join_n > 0:
            ap.error("--join-n встраивает PubChem в обёртку V1FE v4n (pc_join.install(E, V)) — с --e1-own несовместим")
        if args.e1_rank_kernel is not None:
            if len(args.e1_rank_kernel) > 2:
                ap.error("--e1-rank-kernel: KERNEL [FILE]")
            kern = args.e1_rank_kernel[0]
            rfile = args.e1_rank_kernel[1] if len(args.e1_rank_kernel) == 2 else E1_RANK_FILES.get(kern)
            if "/" in kern or not kern:
                ap.error("--e1-rank-kernel: слаг нашего кернела без '<user>/'")
            if rfile is None:
                ap.error(f"--e1-rank-kernel {kern}: имя pickle ранкера неизвестно — укажите вторым значением "
                         f"(известные: {E1_RANK_FILES})")
            if (not rfile.endswith(".pkl") or rfile.startswith("/") or any(p in ("", ".", "..") for p in rfile.split("/"))
                    or any(c in rfile for c in "*?[")):
                ap.error(f"--e1-rank-kernel: файл ранкера — относительный путь *.pkl без шаблонов: {rfile!r}")
            if explicit and explicit[1] != kern:
                ap.error(f"--e1-own задаёт кернел ранкера {explicit[1]}, --e1-rank-kernel — {kern}")
            args.e1_own[1], args.e1_rank_file = kern, rfile
        if args.e1_bank is not None:
            names = [n.strip() for n in args.e1_bank.split(",")]
            if names[0] != "S0" or len(set(names)) != len(names) or not set(names) <= set(E1_BANK_FILES):
                ap.error(f"--e1-bank: S0 первой, без повторов, из {sorted(E1_BANK_FILES)}: {args.e1_bank!r}")
            args.e1_bank = names
    if args.e2_depth is not None and not (2 <= args.e2_depth <= 16 and args.e2_depth != 6):
        ap.error("--e2-depth: 2…16 и не 6 (6 — E006, флаг не нужен)")
    if args.e2_own_fp is not None:
        if not args.e2_own_fp:
            args.e2_own_fp = list(E2OWN_KERNELS)
        if len(args.e2_own_fp) != 2 or not all(E2OWN_REF_RE.fullmatch(k) for k in args.e2_own_fp):
            ap.error("--e2-own-fp: FP_KERNEL ROWS_KERNEL — слаги наших кернелов или '<owner>/<слаг>' сокомандника (выходы с "
                     "FPNet single + merged и со строками ранкеров) или ничего — " + " ".join(E2OWN_KERNELS))
        if any(re.search(r"-hold\d*$", k) for k in args.e2_own_fp):
            ap.error("--e2-own-fp: holdout-кернел (casmi-pvfp-hold<K>, …-long-hold<K>) — его FPNet только для строк "
                     "ранкеров, в рантайм идут полные модели")
        alien = sorted({k.split("/")[0] for k in args.e2_own_fp if "/" in k} - set(E2OWN_TEAM) - {args.user})
        if alien:
            ap.error(f"--e2-own-fp: владельцы {alien} не из команды ({', '.join(sorted(set(E2OWN_TEAM) | {args.user}))}): "
                     "FPNet и строки Engine 2 — только из наших кернелов и кернелов сокомандников")
        fam, rows_fam = e2own_family(args.e2_own_fp[0]), E2OWN_ROWS_FAMILY.get(args.e2_own_fp[1].split("/")[-1])
        if rows_fam not in (None, fam):
            ap.error(f"--e2-own-fp: FP-колонки строк {args.e2_own_fp[1]} посчитаны holdout-FPNet семейства {rows_fam!r}, "
                     f"а FPNet рантайма {args.e2_own_fp[0]} — {fam!r} (масштаб логитов разный): для {E2OWN_LONG_SLUG} "
                     "нужны строки на casmi-pvfp-long-hold<K>")
        if args.e2_nofp:
            ap.error("--e2-own-fp и --e2-nofp: Engine 2 либо на наших FPNet и строках, либо без FP")
    if args.fill_empty_ours and not (args.ours_gap_beta or args.ours_all_beta or args.ours_nogl_beta or args.no_e1):
        ap.error("--fill-empty-ours берёт наш список OURS: нужен --ours-gap-beta / --ours-all-beta / --ours-nogl-beta "
                 "или --no-e1")
    if args.gl_covered_only and args.msnet_lam:
        ap.error("--gl-covered-only и --msnet-lam правят один и тот же вызов rerank_multi в rerank_row")
    if args.clean and not ((args.no_e1 or args.e1_own) and (args.e2_nofp or args.e2_own_fp is not None)):
        ap.error("--clean требует --no-e1 или --e1-own и --e2-nofp или --e2-own-fp: веса Engine 1 ahmedberatozer и "
                 "FP-модели Engine 2 prvsiyan в чистой сборке отключены")
    if args.clean and (args.join_n > 0 or (args.pairtail and args.e2_own_fp is None) or args.zoli_gap_beta):
        ap.error("--clean несовместим с --join-n (Engine 1), --pairtail без --e2-own-fp (строки FPNet megayak) и "
                 "--zoli-gap-beta (WP10)")
    if args.no_e1 and args.join_n > 0:
        ap.error("--join-n встраивает PubChem в Engine 1 — с --no-e1 несовместим")
    if args.e2_nofp and args.pairtail:
        ap.error("--e2-nofp выключает PairTail: его строки и признаки посчитаны FP-моделями")
    if args.drop_unused and not args.e2_nofp:
        ap.error("--drop-unused — только с --e2-nofp: без него хвост DreaMS (hengck23) читается")
    if args.base_src and not args.no_e1:
        ap.error("--base-src — только с --no-e1")
    if args.pc_ours and args.join_n > 0:
        ap.error("--join-n правит ячейку PubChem-канала E006 (pc_runner) — с --pc-ours несовместим")
    if not args.pc_ours and (args.pc_calib or args.pc_rel_th is not None or args.pc_taut_top):
        ap.error("--pc-calib, --pc-rel-th и --pc-taut-top — только с --pc-ours")
    if args.pc_taut_top < 0:
        ap.error("--pc-taut-top ≥ 0")
    if args.pc_e1 is not None:
        if not args.pc_e1:
            args.pc_e1 = list(PC_E1_KERNELS)
        if len(args.pc_e1) != 2 or any("/" in k or not k for k in args.pc_e1):
            ap.error("--pc-e1: два слага наших кернелов без '<user>/' (выходы с S0 и S1) или ничего — "
                     + " ".join(PC_E1_KERNELS))
        if args.pc_ours:
            ap.error("--pc-e1 и --pc-ours — два разных PubChem-канала")
        if args.join_n > 0:
            ap.error("--join-n с --pc-e1 не проверялся (join встраивает PubChem в Engine 1)")
    if args.clean and args.bio_src == "prvsiyan":
        ap.error("--clean --bio-src prvsiyan: ChEBI/LIPID MAPS prvsiyan — CC BY-NC-SA (E2-8); чистая сборка — sergiomalv "
                 "или none")
    if args.bench is not None:
        if not args.clean:
            ap.error("--bench требует --clean: бенчмарк — для чистой линии (веса с кодом обучения)")
        if args.pseudo:
            ap.error("--bench и --pseudo: тест подменяется либо бенчмарком, либо псевдотестом")
        if args.pc_ours:
            ap.error("--bench с --pc-ours: маски PubChem-канала написаны для канала E006 (--pc-e1)")
        if not E2OWN_REF_RE.fullmatch(args.bench):
            ap.error(f"--bench: слаг кернела бенчмарка или '<owner>/<слаг>': {args.bench!r}")
        if "/" in args.bench and args.bench.split("/")[0] not in set(E2OWN_TEAM) | {args.user}:
            ap.error(f"--bench: владелец кернела не из команды ({', '.join(sorted(set(E2OWN_TEAM) | {args.user}))})")
        if args.e1_bank is not None:            # модели, видевшие структуры бенчмарка (research-provenance.md)
            ap.error("--bench и --e1-bank: банки FPNet Engine 1 с S0 / S1 видели весь train (только H — "
                     "--holdout-models)")
        if (args.e1_own is not None or args.pc_e1 is not None) and not args.holdout_models:
            ap.error("--bench с --e1-own / --pc-e1 требует --holdout-models: S0 и S1 (банк Engine 1, PubChem-канал) "
                     "видели весь train, в том числе структуры бенчмарка")
        if args.e2_nofp and args.e2_nofp_ours is None:
            ap.error("--bench с --e2-nofp требует --e2-nofp-ours: в запросах строк megayak — все структуры npx")
    if args.holdout_models:
        if args.e1_own is None or args.pc_e1 is None:
            ap.error("--holdout-models меняет банк Engine 1 (--e1-own) и модели PubChem-канала (--pc-e1): нужны оба")
        if args.e1_bank is not None:
            ap.error("--holdout-models и --e1-bank: банк Engine 1 — только H")
    if args.e2_nofp_ours is not None:
        if not args.e2_nofp:
            ap.error("--e2-nofp-ours — только с --e2-nofp (nofp-ранкер Engine 2 без FPNet)")
        if not E2OWN_REF_RE.fullmatch(args.e2_nofp_ours) or re.search(r"-hold\d*$", args.e2_nofp_ours):
            ap.error(f"--e2-nofp-ours: слаг кернела строк или '<owner>/<слаг>': {args.e2_nofp_ours!r}")
        if "/" in args.e2_nofp_ours and args.e2_nofp_ours.split("/")[0] not in set(E2OWN_TEAM) | {args.user}:
            ap.error(f"--e2-nofp-ours: владелец кернела не из команды ({', '.join(sorted(set(E2OWN_TEAM) | {args.user}))})")
    if args.e2_nofp_bal is not None and args.e2_nofp_ours is None:
        ap.error("--e2-nofp-bal — только с --e2-nofp-ours (веса классов nofp-ранкера на наших строках)")
    if args.e2_banks is not None:
        if not args.e2_nofp or args.e2_nofp_ours is None:
            ap.error("--e2-banks — только с --e2-nofp и --e2-nofp-ours: строки nofp-ранкера должны быть посчитаны на тех же "
                     "банках (FP-линия на наших банках не поддержана)")
        if args.bio_src is not None:
            ap.error("--e2-banks и --bio-src: --e2-banks заменяет и ChEBI / LIPID MAPS (bio_* — из нашего кернела банков)")
        if args.bench is not None:
            ap.error("--e2-banks и --bench: маски бенчмарка собраны по *_meta.pkl банков prvsiyan / sergiomalv (R9)")
        if not E2OWN_REF_RE.fullmatch(args.e2_banks):
            ap.error(f"--e2-banks: слаг кернела банков или '<owner>/<слаг>': {args.e2_banks!r}")
        if "/" in args.e2_banks and args.e2_banks.split("/")[0] not in set(E2OWN_TEAM) | {args.user}:
            ap.error(f"--e2-banks: владелец кернела не из команды ({', '.join(sorted(set(E2OWN_TEAM) | {args.user}))})")
        if args.e2_nofp_ours.split("/")[-1] in E2BANKS_OLD_ROWS:
            ap.error(f"--e2-banks с --e2-nofp-ours {args.e2_nofp_ours}: строки посчитаны на банках prvsiyan / sergiomalv; "
                     "нужны строки на наших банках (prepare_kaggle_e2rows.py --banks, casmi-e2rows-ob)")
        err = e2banks_rows_error(e2nofp_ours_ref(args), e2banks_ref(args))
        if err:                                 # allowlist: иначе ошибка вылезла бы только в коммите на Kaggle (GPU)
            ap.error(f"--e2-banks с --e2-nofp-ours {args.e2_nofp_ours}: {err}; нужны строки на этих банках "
                     "(prepare_kaggle_e2rows.py --banks, casmi-e2rows-ob)")
    if args.dump_keys is not None and not (args.pseudo or args.bench):
        ap.error("--dump-keys — только с --pseudo или --bench (дамп)")
    if (args.ice_budget is not None or args.gl_budget is not None) and args.bench:
        ap.error("--ice-budget / --gl-budget — не с --bench (бюджеты бенчмарка — по его размеру)")
    for name, v in (("--ice-budget", args.ice_budget), ("--gl-budget", args.gl_budget)):
        if v is not None and not 0 < v <= 6 * 3600:
            ap.error(f"{name}: 1…21600 с: {v}")
    if (args.n1_joint or args.n1_budget is not None) and not args.n1a:
        ap.error("--n1-joint и --n1-budget — только с --n1a")
    if args.n1_budget is not None and not 60 <= args.n1_budget <= 3600:
        ap.error(f"--n1-budget: 60…3600 с: {args.n1_budget}")
    if args.n1a and (args.pseudo or args.bench):
        ap.error("--n1a с --pseudo / --bench: pseudo_eval не переигрывает N1 (в дампе нет N1_GL_MIDS)")
    if args.n1a and (args.zoli_gap_beta or args.ours_nogl_beta):
        ap.error("--n1a с --zoli-gap-beta / --ours-nogl-beta: их ветки требуют `not gl`, прокси-GL их выключил бы")
    if args.n1_joint and args.msnet_lam:
        ap.error("--n1-joint и --msnet-lam правят один и тот же вызов rerank_multi в rerank_row")
    if args.n1a and args.ours_gap_beta and not args.n1_joint:
        ap.error("--n1a с --ours-gap-beta требует --n1-joint: N1-GAP-GUARD оставляет прокси только при конечном ICE, "
                 "complement v15 — только без него; вместе — пусто")
    if args.ice_wheels is not None and not args.own_ice:
        ap.error("--ice-wheels — только с --own-ice (колёса site нашего раннера ICEBERG)")
    if args.own_ice:
        if not args.own_gl:
            ap.error("--own-ice требует --own-gl: без своего раннера GLACIER не проверялось (GLACIER и N1 берут колёса "
                     "site из ICE_PKG/wheels; строка run_manifest — после строки OWN-GL)")
        if args.pseudo or args.bench:
            ap.error("--own-ice с --pseudo / --bench: не проверялось (дамп и переигровка pseudo_eval сверены с модулем "
                     "ice_fuse обёртки)")
        args.ice_wheels = args.ice_wheels or OWN_ICE_WHEELS[0]
    if args.pin_ahmed_sha and not args.own_ice:
        ap.error("--pin-ahmed-sha — только с --own-ice (план c-линии §4: атрибуция и пины ahmed — в версии со своим "
                 "раннером; без него в атрибуции остаются тексты про обёртки casmi26-iceberg / -glacier)")
    if args.e1_det and (args.no_e1 or args.e1_own is not None):
        ap.error("--e1-det — только с Engine 1 ahmed (casmi.engine v4b): без --no-e1 и --e1-own")
    if args.e1_det and not args.pin_ahmed_sha:
        ap.error("--e1-det требует --pin-ahmed-sha: блок E1-DET сверяет sha256 пересобираемого casmi.engine с пином "
                 "AHMED_SHA_PINS (патч — только к закреплённому engine.py d914bf9d…)")
    if args.provenance and not (args.pin_ahmed_sha and args.n1a and args.n1_joint and args.pc_cand_gate):
        ap.error("--provenance — только c-линия с --pin-ahmed-sha --n1a --n1-joint --pc-cand-gate: "
                 "PROV_FIXES правят тексты этих флагов")
    if args.provenance and args.e1_mix:
        ap.error("--provenance с --e1-mix: диагностика, не финал; текст casmi26-v4b-models в JSON для неё неверен")
    if args.e1_det and (args.pseudo or args.bench):
        ap.error("--e1-det с --pseudo / --bench: не проверялось (бенчмарк правит ячейку Engine 1)")
    if args.v4b_own:
        if not args.pin_ahmed_sha:
            ap.error("--v4b-own требует --pin-ahmed-sha: пины без fe_D.pt / ranker_v4b.pkl и сторож ставятся в блок "
                     "AHMED-SHA ячейки настройки")
        if args.no_e1 or args.e1_own is not None or args.clean:
            ap.error("--v4b-own — только с Engine 1 ahmed (V1FE v4b): без --no-e1, --e1-own, --clean")
        if args.pseudo or args.bench:
            ap.error("--v4b-own с --pseudo / --bench: не проверялось")
    if args.e1_mix is not None:
        try:
            args.e1_mix = parse_e1_mix(args.e1_mix)
        except ValueError as e:
            ap.error(str(e))
        if args.v4b_own:
            ap.error("--e1-mix с --v4b-own: c21 уже собран флагом --v4b-own (сторож), --e1-mix — только диагностика")
        if not args.pin_ahmed_sha:
            ap.error("--e1-mix требует --pin-ahmed-sha: файлы ahmed (и MANIFEST V4B) сверяются как в c19")
        if args.no_e1 or args.e1_own is not None or args.clean:
            ap.error("--e1-mix — только с Engine 1 ahmed (V1FE v4b): без --no-e1, --e1-own, --clean")
        if args.pseudo or args.bench:
            ap.error("--e1-mix с --pseudo / --bench: не проверялось")
    if args.n1a and not Path(args.n1a).is_file():
        ap.error(f"--n1a: нет скачанного ноутбука {args.n1a} (ahmedberatozer/casmi26-v15-n1a или seyitkaangunes "
                 "…-lb-0-452; kaggle kernels pull … -m -p artifacts/kaggle/n1_src/v15)")
    if args.pc_cand_gate:
        if args.pc_ours:
            ap.error("--pc-cand-gate с --pc-ours: наш канал (casmi.pubchem_channel) переводит f·z и S в шкалу гейта "
                     "калибровкой (Calibration.apply), поштучных доказательств лидера в его выходе нет — гейт pc465 "
                     "только для канала E006 (c-линия, --pc-e1)")
        if args.clean and not args.pc_e1:
            ap.error("--pc-cand-gate: PubChem-канал выключен (--clean без --pc-e1) — продвигать нечего")
        if args.join_n > 0:
            ap.error("--pc-cand-gate с --join-n не проверялся (join правит ячейку канала)")
        if args.pseudo or args.bench:
            ap.error("--pc-cand-gate с --pseudo / --bench: pseudo_eval переигрывает старый гейт по pc_raw (S, top_pop, "
                     "fz_top лидера канала)")
    if (args.pseudo or args.bench) and args.dump_keys is None:
        args.dump_keys = PSEUDO_DUMP_KEYS[0]
    if args.no_e1 and args.base_src is None:
        args.base_src = "ours"
    return args


def build(args: argparse.Namespace) -> tuple[dict, dict]:
    """Ноутбук и kernel-metadata форка E006 по флагам (без записи на диск)."""
    nb = json.load(open(args.src))
    notes = []
    if args.join_n > 0:
        assert args.join_src, "--join-n требует --join-src"
        join_src = embedded_module(json.load(open(args.join_src)), "pc_join.py")
        patch_cell(nb, PC_RUN_OLD, [(PC_WRITE_OLD, PC_WRITE_NEW.format(n=args.join_n, max_lib=args.join_max_lib)),
                                    (PC_LOADED_OLD, PC_LOADED_NEW)])
        patch_cell(nb, ENGINE_OLD, [(ENGINE_OLD, ENGINE_OLD + ENGINE_ADD.format(src=join_src))])
        patch_cell(nb, "POOLPOP_MU = 0.15", [(LOOP_INIT_OLD, LOOP_INIT_NEW), (RUN_OLD, RUN_NEW), (APPEND_OLD, APPEND_NEW),
                                             (DONE_OLD, DONE_NEW)])
        notes.append(f"the PubChem join of huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0, "
                     f"pc_join.py): the best {args.join_n} PubChem-only candidates of molecules with lib_max < "
                     f"{args.join_max_lib} are ranked by the main engine together with the pool candidates")
    if args.pairtail:                           # --e2-own-fp: на наших строках e2_pair_rows_ours.npz
        patch_cell(nb, "ENG_FILES = {", [(ENG_WRITE_OLD, pairtail_source(bool(args.e2_own_fp)) + ENG_WRITE_OLD),
                                         (PAIRTAIL_CHECK_OLD, PAIRTAIL_CHECK_NEW)])
        notes.append("the PairTail ranker in engine 2 (imranarif536 V44 PairTail, "
                     + ("trained on our rows e2_pair_rows_ours.npz" if args.e2_own_fp else "megayak sim_rank_rows_fppair.npz")
                     + "): LambdaRank ranks blended 0.85/0.15 with the engine-2 blend, engine-2 top-1 locked")
    if args.e2_nofp:                            # WP3 (a, b) — исходники Engine 2; (d) — датасеты ниже; (e) — DreaMS
        patch_literal(nb, "ENG_FILES = {", "fp_models = sorted(p for p in glob.glob(", E2NOFP_RUNNER)
        patch_literal(nb, "ENG_FILES = {", "def fit_pv_rankers(", E2NOFP_ENGINE)
        notes.append("engine 2 without fingerprint models: only the " + ("nofp ranker" if args.e2_nofp_ours else
                                                                          "megayak nofp ranker")
                     + " (no prvsiyan FPNet, no pv ranker on rank_train.npz, no PairTail)")
    nofp_ref = None
    if args.e2_nofp_ours:                       # BM2: nofp-ранкер на наших строках вместо строк megayak
        nofp_ref, nofp_note = patch_e2_nofp_ours(nb, args)
        notes.append(nofp_note)
    if args.e2_nofp_bal:                        # rowsdiag: доля веса класса 1 = W_A на наших строках
        notes.append(patch_e2_nofp_bal(nb, args))
    if args.e2_depth is not None:               # m5: глубина HGB-ранкеров Engine 2 (dmitriigluzdov v51)
        notes.append(patch_e2_depth(nb, args))
    e2_ks = []
    if args.e2_own_fp:                          # WP8: Engine 2 на наших FPNet и строках ранкеров (m6)
        e2_ks, e2_note = patch_e2_own_fp(nb, args)
        notes.append(e2_note)
    if args.e2_nofp or args.clean:
        drop_dreams_tail(nb)
        patch_cell(nb, V11_DREAMS_OLD, [(V11_DREAMS_OLD, V11_DREAMS_NEW)])
        notes.append("the DreaMS mass tail of the final pass removed (hengck23-dreams-enveda-casmi26)")
    if args.drop_unused:
        notes.append("unused inputs detached (" + ", ".join(UNUSED_DROP) + ")")
    ours_ds = []
    if args.ours_gap_beta or args.ours_all_beta or args.ours_nogl_beta or args.no_e1:   # --no-e1: OURS — основа BASE
        code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
        i_eng = next(i for i in code if "ENG_FILES = {" in "".join(nb["cells"][i]["source"]))
        src = ours_runner_source(config.PROJECT_ROOT / "notebooks" / "casmi26_submission.ipynb", k=40,
                                 model=args.ours_model, extra=args.no_e1)
        cell = OURS_CELL.format(src=src, user=args.user)
        if args.ours_kernel:                    # выход этапа обучения — ещё один вход нашего пайплайна (его models/)
            assert cell.count(OURS_KERNEL_AT) == 1
            cell = cell.replace(OURS_KERNEL_AT, OURS_KERNEL_LINK.format(
                kernel=args.ours_kernel, model=args.ours_model, model_json=f"{args.ours_model}.json") + OURS_KERNEL_AT)
        body = cell + "\n" + GAP_FUSE3.format(
            beta=args.ours_gap_beta, beta_all=args.ours_all_beta, beta_nogl=args.ours_nogl_beta)
        if args.zoli_gap_beta:
            body += "\n" + ZOLI_CELL.format(beta=args.zoli_gap_beta)
        nb["cells"].insert(i_eng + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                       "source": body.splitlines(keepends=True)})
        zoli_report = '            "zoli_rows": sum(bool(a.get("zoli")) for a in audits),\n' if args.zoli_gap_beta else ""
        patch_cell(nb, "def _factorial_entry(scope):", [
            (GAP_BRANCH_OLD, GAP_BRANCH_ZOLI if args.zoli_gap_beta else GAP_BRANCH_NEW),
            (GAP_REPORT_OLD, GAP_REPORT_NEW + zoli_report), (ALL_BRANCH_OLD, ALL_BRANCH_NEW)])
        ours_ds = [f"{args.user}/casmi-code", f"{args.user}/casmi-artifacts", f"{args.user}/casmi-static",
                   f"{args.user}/rdkit-wheel"] + (ZOLI_DATASETS if args.zoli_gap_beta else [])
        if args.zoli_gap_beta:
            notes.append(f"the core retrieval of teammate zoli800's V7 (no GLACIER, no generation) for molecules without "
                         f"[M+H]+, as another fusion vote (weight {args.zoli_gap_beta}) where E006 has no GLACIER/ICE")
        if args.clean or args.no_e1 or args.e2_nofp or args.e1_own or args.e2_own_fp:   # новые сборки: только заданные веса
            parts = [f"weight {b} {w}" for b, w in ((args.ours_all_beta, "for all molecules"),
                                                    (args.ours_nogl_beta, "for molecules without GLACIER"),
                                                    (args.ours_gap_beta, "only for molecules with no GLACIER and no "
                                                                         "finite ICEBERG score")) if b]
            if parts:
                notes.append(f"our {args.ours_model} list as an extra metric-identity fusion vote: " + ", ".join(parts)
                             + (" (the base list is the same list, so there it only gets more weight against engine 2)"
                                if args.base_src == "ours" else ""))
        else:                                   # прежние сборки — заметка побайтно как была
            notes.append(f"our {args.ours_model} list as a third metric-identity fusion vote: weight {args.ours_all_beta} "
                         f"for all molecules, {args.ours_nogl_beta} for molecules without GLACIER, {args.ours_gap_beta} "
                         "only for molecules with no GLACIER and no finite ICEBERG score")
    if args.no_e1:                              # WP5: ячейки Engine 1 → локальный chem + BASE из OURS / RRF(OURS, ENG)
        replace_cell(nb, "## 5. Engine 1:", NO_E1_DOC)
        replace_cell(nb, "from casmi.build import build_spec_cache", NO_E1_SHIM)
        replace_cell(nb, "import v1engine", NO_E1_STUB)
        replace_cell(nb, "## 6. Main candidate lists",
                     NO_E1_BASE_DOC.replace("__MODEL__", args.ours_model).replace("__BASE_SRC__", repr(args.base_src)))
        replace_cell(nb, "POOLPOP_MU = 0.15", NO_E1_BASE.replace("__BASE_SRC__", repr(args.base_src)))
        patch_cell(nb, NO_E1_DEL_OLD, [(NO_E1_DEL_OLD, NO_E1_DEL_NEW)])
        patch_cell(nb, NO_E1_MAN_OLD, [(NO_E1_MAN_OLD, NO_E1_MAN_NEW)])
        notes.append(f"no engine 1 (ahmedberatozer v4n): base lists = {args.base_src!r} ('ours': our {args.ours_model} "
                     f"list; 'rrf': metric-key RRF of our {args.ours_model} list, weight 1.0, and engine 2, weight 0.6), "
                     "no pool-popularity re-rank, a local metric key instead of ahmedberatozer's chem module")
    e1_ds = []
    if args.e1_own:                             # WP7: Engine 1 = E1-lite (наш MIT-порт, наш S0, наш ранкер E1-lite)
        e1_ds, e1_note = patch_e1_own(nb, args)
        notes.append(e1_note)
    pc_ds, pc_off = [], args.clean and not (args.pc_ours or args.pc_e1)
    if args.clean:                              # WP0: без путей/MANIFEST v4b и v3 и без их описаний
        patch_cell(nb, C7_V_OLD, [(C7_DOC_OLD, C7_DOC_E1_OWN if args.e1_own else C7_DOC_NEW), (C7_V_OLD, C7_V_NEW),
                                  (C7_MAN_OLD, C7_MAN_NEW)])
        replace_cell(nb, SETUP_DOC_MARK, SETUP_DOC.replace(
            "__PC_OFF__", ", but the PubChem channel that uses them is off" if pc_off else
            " and passed to our PubChem-channel runner" if args.pc_ours else
            " and passed to E006's PubChem-channel runner (on our FPNet pair)" if args.pc_e1 else ""))
    if args.e2_nofp:                            # --e2-nofp-ours: ранкер — на наших строках (описание яч. 3)
        patch_cell(nb, ENG_DOC_OLD[0][0], ENG_DOC_OLD[:2] + [(ENG_DOC_OLD[2][0], E2NOFP_OURS_DOC.replace(
            "__KERNEL__", args.e2_nofp_ours))] if args.e2_nofp_ours else ENG_DOC_OLD)
    if args.bio_src in ("sergiomalv", "none"):  # ChEBI / LIPID MAPS не prvsiyan (датасеты — ниже)
        notes.append(patch_bio(nb, args))
    banks_ref = None
    if args.e2_banks:                           # E2-BANKS: банки кандидатов Engine 2 — наш кернел (датасеты — ниже)
        banks_ref, banks_note = patch_e2_banks(nb, args)
        notes.append(banks_note)
    if pc_off:                               # FPNet A+B (v3) отключён, своего канала нет — PubChem выключен
        replace_cell(nb, "## 4. PubChem-only channel", PC_OFF_DOC)
        replace_cell(nb, PC_RUN_OLD, PC_OFF_CELL)
        patch_cell(nb, PC_OFF_SMOKE_OLD, [(PC_OFF_SMOKE_OLD, PC_OFF_SMOKE_NEW)])
        replace_cell(nb, "'''## 8. Gated PubChem merge", PC_MERGE_DOC)
        notes.append("the PubChem-only channel is off (its FPNet A+B has no published training code)")
    if args.pc_ours:                            # WP4: свой раннер; пороги гейта — константы его ячейки
        pc_ds, pc_note = patch_pc_ours(nb, args)
        pc_ds = [d for d in pc_ds if d not in ours_ds]
        notes.append(pc_note)
    if args.pc_e1:                              # план B WP4: канал E006 как есть на нашей паре FPNet S0 + S1
        pc_ds, pc_note = patch_pc_e1(nb, args)
        notes.append(pc_note)
    if args.clean:
        notes.append("CLEAN build: dataset allowlist; no third-party weights without published training code "
                     "(ahmedberatozer fpnet-full1 / v4b / v3, prvsiyan fp-models-v2 / ranker-features, hengck23 DreaMS, "
                     "zoli800)")
    ms_ds = []
    if args.msnet_lam:
        i_fac = next(i for i, c in enumerate(nb["cells"]) if "def _factorial_entry(scope):" in "".join(c["source"]))
        nb["cells"].insert(i_fac, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                   "source": MSNET_CELL.format(lam=args.msnet_lam).splitlines(keepends=True)})
        patch_cell(nb, "def _factorial_entry(scope):", [(MS_GL_OLD, MS_GL_NEW)])
        ms_ds = [f"{args.user}/casmi-code-gnn", f"{args.user}/casmi-msnet-models"]
        notes.append(f"MSNet scores (multi-spectrum bi-encoder trained against hard isomer decoys) as an extra "
                     f"same-formula re-scorer next to GLACIER, weight {args.msnet_lam}")
    notes += patch_l0(nb, args)                 # шаг 0 комбинатора изомеров; без флагов — ничего
    if args.n1a:                                # N1A (+ челленджер): после patch_l0 — m-линия правит его GLC_GL_NEW
        notes += patch_n1(nb, args)
    if args.own_gl:                             # OWN-GL: после patch_n1 (якорь run_manifest уже с N1_REPORT)
        notes.append(patch_own_gl(nb, args))
    if args.own_ice:                            # OWN-ICE: после patch_own_gl (якорь run_manifest — строка OWN-GL)
        notes.append(patch_own_ice(nb, args))
    if args.pin_ahmed_sha:                      # AHMED-SHA: пины всех файлов ahmed в ячейке настройки после def sha256
        notes.append(patch_pin_ahmed_sha(nb, args.user if args.v4b_own else None))
    if args.e1_det:                             # E1-DET: пересборка casmi.engine в ячейке E1 до создания Engine
        notes.append(patch_e1_det(nb))
    if args.v4b_own:                            # V4B-OWN: MANIFEST бандла k9, V1FE на [A, B, D'], R1 (сторож — выше)
        notes.append(patch_v4b_own(nb, args.user))
    if args.e1_mix:                             # E1-MIX: блок после сверки MANIFEST V4B, V1FE / ранкер варианта
        notes.append(patch_e1_mix(nb, args.e1_mix, args.user))
    if args.pc_rel is not None and not args.pc_ours:   # с --pc-ours порог продвижения — в ячейке канала
        patch_cell(nb, PC_REL_OLD, [(PC_REL_OLD, PC_REL_NEW.format(rel=args.pc_rel))])
        notes.append(f"the PubChem promote-to-rank-1 structure-margin threshold rel > {args.pc_rel:g} instead of 250 "
                     "(seyitkaangunes/casmi26-e006-pubchem-promo-rel-150-lb-0-446)")
    if args.pc_cand_gate:                       # гейт pc465: после --pc-rel (строка правила — с его порогом)
        notes.append(patch_pc_cand_gate(nb, args))
    pseudo_ds, bref = [], None
    if args.pseudo or args.bench:               # дамп K3: ключи по --dump-keys, исходники ячеек слияния, мета прогона
        dump = fill(PSEUDO_DUMP, {
            "__KEYS_MODE__": repr(args.dump_keys), "__RANK2_MODE__": repr("rank2" if args.e2rank2 else None),
            "__PC_REL_PROMO__": repr(float(250.0 if args.pc_rel is None else args.pc_rel)),
            "__SOURCES__": dump_sources(), "__BENCH__": repr(bool(args.bench)),
            "__HOLDOUT__": repr(bool(args.holdout_models))})
        if args.no_e1:                          # + библиотечное сходство нашего пайплайна (калибровка LIB_TAU)
            assert dump.count(PSEUDO_DUMP_NOE1_OLD) == 1
            dump = dump.replace(PSEUDO_DUMP_NOE1_OLD, PSEUDO_DUMP_NOE1_NEW)
        if args.pc_ours:                        # + пороги гейта нашего канала и итог раннера (калибровка офлайн)
            assert dump.count(PSEUDO_DUMP_PC_OLD) == 1
            dump = dump.replace(PSEUDO_DUMP_PC_OLD, PSEUDO_DUMP_PC_NEW)
        if args.pc_e1:                          # + REL_TH и модели / порог продвижения канала план B
            assert dump.count(PSEUDO_DUMP_PC_OLD) == 1
            dump = dump.replace(PSEUDO_DUMP_PC_OLD, PSEUDO_DUMP_PC_E1_NEW)
        if args.gl_covered_only or args.fill_empty_ours:   # + флаги шага 0: pseudo_eval сверяет с ними контроль
            assert dump.count(PSEUDO_DUMP_L0_OLD) == 1
            dump = dump.replace(PSEUDO_DUMP_L0_OLD, PSEUDO_DUMP_L0_NEW)
        if args.bench:                          # бенчмарк: тест, отфильтрованный train, маски — в каждом движке
            bref = bench_ref(args)
            patch_cell(nb, PSEUDO_COMP_OLD, [(PSEUDO_COMP_OLD, fill(BENCH_COMP_NEW, {
                "__KERNEL__": repr(bref), "__FILES__": repr(BENCH_FILES), "__FIND_NAMES__": repr(e2own_find_names()),
                "__TRAIN__": repr(BENCH_TRAIN), "__REF_MOLS__": repr(BENCH_REF_MOLS),
                "__MIN_LISTS__": repr(BENCH_MIN_LISTS)}))])
            patch_bench(nb, args)
        else:
            patch_cell(nb, PSEUDO_COMP_OLD, [(PSEUDO_COMP_OLD, PSEUDO_COMP_NEW)])
        patch_cell(nb, PSEUDO_PRE_OLD, [(PSEUDO_PRE_OLD, PSEUDO_PRE_NEW)])
        i_mi = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and PSEUDO_IDENT_AT in "".join(c["source"])]
        assert len(i_mi) == 1, ("PSEUDO-IDENT: ячейка метрики", i_mi)
        nb["cells"].insert(i_mi[0] + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                         "source": PSEUDO_IDENT_CELL.splitlines(keepends=True)})
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": dump.splitlines(keepends=True)})
        if args.pseudo:                         # X1: скоры E1 до обрезки BASE ячейкой ICE (ячейка — сразу после BASE)
            i_b = [i for i, c in enumerate(nb["cells"])
                   if c["cell_type"] == "code" and PSEUDO_E1_AT in "".join(c["source"])]
            assert len(i_b) == 1, ("PSEUDO-E1: ячейка BASE", i_b)
            nb["cells"].insert(i_b[0] + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                            "source": PSEUDO_E1_CELL.splitlines(keepends=True)})
        i_eng = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
        nb["cells"].insert(i_eng + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                       "source": PSEUDO_ENG_FILL.splitlines(keepends=True)})
        if args.pseudo:
            pseudo_ds = [args.pseudo]
            notes.append(f"PSEUDO run on {args.pseudo} (MassBank structures outside train) with a dump for offline "
                         "evaluation")
        else:
            notes.append(BENCH_NOTE.format(ref=bref))
    if args.e2rank2:                            # после PSEUDO_DUMP: дамп — вывод слияния до хеджа (pseudo_eval)
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": E2RANK2_CELL.splitlines(keepends=True)})
        notes.append("the engine-2 rank-2 insert of antriksharya/casmi26-e006-e2rank2 (engine-2 top-1 at rank 2 when it "
                     "differs from the final rank 1)")
    if args.fill_empty_ours:                    # последней ячейкой: после rank2 (если есть), перед итоговым сабмитом
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": FILL_GUARD_CELL.splitlines(keepends=True)})
    if args.pseudo or args.bench:               # K3: итоговый сабмит — после rank2 и FILL; бенчмарк: копия train — прочь
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": (PSEUDO_DUMP_FINAL + (BENCH_CLEANUP if args.bench else "")).splitlines(keepends=True)})
    if args.ice_budget is not None:             # бюджеты ICE / GLACIER скрытого теста (коммит-прогон: smoke, свой бюджет)
        patch_cell(nb, BENCH_ICE_AT, [(BENCH_ICE_AT, BENCH_ICE_AT.replace(", 5400, ", f", {args.ice_budget}, "))])
        notes.append(f"ICE budget {args.ice_budget} s instead of 5400 s (coverage must not depend on machine speed)")
    if args.gl_budget is not None:
        patch_cell(nb, BENCH_GL_AT, [(BENCH_GL_AT, BENCH_GL_AT.replace(", 1.0, 4000\n", f", 1.0, {args.gl_budget}\n"))])
        notes.append(f"GLACIER budget {args.gl_budget} s instead of 4000 s")
    if args.robust:                             # после всех ячеек: rank2 уже на месте, встроенный код окончательный
        notes += patch_robust(nb)
    attribution = []
    if args.clean or args.no_e1 or args.e2_nofp or args.e1_own or args.e2_own_fp:   # WP0: атрибуция + пометки в титрах
        credits = [CREDITS_MORE]
        if args.no_e1 or args.e1_own:
            label = e1_bank_label(args) if args.e1_own else None
            credits.append((CREDITS_E1[0], (CREDITS_E1_OWN if args.e1_own else CREDITS_E1[1]).replace(
                "__PC_FP__", ", nor the FPNet A+B of the PubChem channel" if args.clean or args.pc_ours or args.pc_e1
                else "; the PubChem channel still uses his FPNet A+B").replace(
                E1_BANK_CREDITS_OLD, f"on our FPNets {label} and our ranker" if label else
                HOLDOUT_E1_CREDITS if args.holdout_models else E1_BANK_CREDITS_OLD)))
        if args.e2_nofp:
            credits.append(CREDITS_PV)
        if args.e2_own_fp:                      # FPNet и строки prvsiyan не грузятся: Engine 2 — на наших
            credits.append((CREDITS_PV[0], E2OWN_CREDITS_PV))
        if args.e2_nofp or args.clean:
            credits.append(CREDITS_DREAMS)
        patch_cell(nb, CREDITS_MARK, credits)
        attribution = [ATTRIBUTION.replace("__MODEL__", args.ours_model).replace(
            "__KERNEL__", f", and the output of our training notebook {args.ours_kernel}" if args.ours_kernel else "")]
        if args.pc_ours:
            assert attribution[0].count(ATTRIBUTION_PC_AT) == 1
            attribution = [attribution[0].replace(ATTRIBUTION_PC_AT, ATTRIBUTION_PC)]
        if args.pc_e1:                          # --holdout-models: оба слота — H одного кернела
            assert attribution[0].count(ATTRIBUTION_PC_AT) == 1
            att_pc = _subst(ATTRIBUTION_PC_E1, [HOLDOUT_PC_ATTR]) if args.holdout_models else ATTRIBUTION_PC_E1
            attribution = [attribution[0].replace(ATTRIBUTION_PC_AT, att_pc.replace(
                "__KERNELS__", " and ".join(f"`{k}`" for k in dict.fromkeys(pc_e1_kernels(args)))))]
        if args.bio_src in BIO_ATTR_NEW:
            assert attribution[0].count(BIO_ATTR_OLD) == 1
            attribution = [attribution[0].replace(BIO_ATTR_OLD, BIO_ATTR_NEW[args.bio_src])]
        if args.e2_banks:                       # E2-BANKS: пулы COCONUT и ChEBI / LIPID MAPS prvsiyan заменены нашими
            attribution = [_subst(attribution[0], [(BIO_ATTR_OLD, E2BANKS_ATTR_ENG), E2BANKS_DATA])]
        if args.e1_own:
            assert attribution[0].count(ATTRIBUTION_E1_AT) == 1
            att_e1 = ATTRIBUTION_E1_OWN
            if e1_bank_label(args):                 # --e1-bank: банк из нескольких наших моделей
                att_e1 = _subst(att_e1, [(E1_BANK_ATTR_OLD, f"with our FPNets {e1_bank_label(args)}\n  ("
                                          + ", ".join(f"`{k}`" for k in e1_bank_kernels(args))
                                          + "; our training loop, train.parquet only; logits averaged) as its FP bank")])
            if args.holdout_models:                 # --holdout-models: банк — одна H
                att_e1 = _subst(att_e1, [(E1_BANK_ATTR_OLD, HOLDOUT_E1_ATTR)])
            attribution = [attribution[0].replace(ATTRIBUTION_E1_AT, att_e1.replace(
                "__S0__", args.e1_own[0]).replace("__RANK__", args.e1_own[1]) + ATTRIBUTION_E1_AT)]
        if args.e2_depth is not None:           # --e2-depth: источник правки (dmitriigluzdov v51) — и в атрибуции
            assert attribution[0].count(E2_DEPTH_ATTR_AT) == 1
            attribution = [attribution[0].replace(E2_DEPTH_ATTR_AT, E2_DEPTH_ATTR.format(n=args.e2_depth)
                                                  + E2_DEPTH_ATTR_AT)]
        if args.e2_own_fp:                      # --e2-own-fp: строки megayak не используются; наши FPNet и строки
            assert attribution[0].count(E2_DEPTH_ATTR_AT) == 1
            att = (E2OWN_ATTR.replace("__MODELS__", " + ".join(f"`{m}`" for m in e2own_models(args.e2_own_fp[0])))
                   .replace("__FP__", args.e2_own_fp[0]).replace("__ROWS__", args.e2_own_fp[1])
                   .replace("__FILES__", ", ".join(f"`{r[1]}`" for r in e2own_rows(args.pairtail)))
                   .replace("__PT__", E2OWN_ATTR_PT if args.pairtail else ""))
            attribution = [_subst(attribution[0], [E2OWN_ATTR_MEGAYAK, (E2_DEPTH_ATTR_AT, att + E2_DEPTH_ATTR_AT)])]
        if args.e2_nofp_ours:                   # --e2-nofp-ours: строки megayak не используются; наши строки nofp
            attribution = [_subst(attribution[0], [E2OWN_ATTR_MEGAYAK, (E2_DEPTH_ATTR_AT, E2NOFP_OURS_ATTR.replace(
                "__KERNEL__", args.e2_nofp_ours) + E2_DEPTH_ATTR_AT)])]
        if args.e2_banks:                       # E2-BANKS: наши банки кандидатов, их источники и лицензии
            attribution = [_subst(attribution[0], [(E2_DEPTH_ATTR_AT, E2BANKS_ATTR.replace("__KERNEL__", args.e2_banks)
                                                    + E2_DEPTH_ATTR_AT)])]
        if args.n1a:                            # N1A / челленджер: авторы и лицензии — перед пунктом ICEBERG / GLACIER
            attribution = [_subst(attribution[0], [(ATTRIBUTION_E1_AT, n1_attr(args) + ATTRIBUTION_E1_AT)])]
        if args.pc_cand_gate:                   # гейт pc465: sanpier V2 / dmitriigluzdov V26 / откат hailonglv
            attribution = [_subst(attribution[0], [(ATTRIBUTION_E1_AT, PCG_ATTR + ATTRIBUTION_E1_AT)])]
        if args.own_gl:                         # OWN-GL: обёртка GLACIER не используется, только чекпойнт
            attribution = [_subst(attribution[0], [OWN_GL_ATTR])]
        if args.own_ice:                        # OWN-ICE: текст OWN-GL → оба раннера свои; чекпойнты — наши экспорты
            attribution = [_subst(attribution[0], [OWN_ICE_ATTR[args.ice_wheels], OWN_ICE_ATTR_CKPT])]
        if args.pin_ahmed_sha:                  # AHMED-SHA: код обучения ahmed (compliance §1) и пины его файлов
            attribution = [_subst(attribution[0], [AHMED_SHA_ATTR])]
        if args.v4b_own:                        # V4B-OWN: веса ahmed без fe_D / ranker_v4b, абзац c12-R, CC BY DreaMS
            attribution = [_subst(attribution[0], [v4b_own_attr(args.user)])]
    for c in nb["cells"]:                       # все ячейки должны компилироваться
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        f"# CASMI26 E006 fork: {args.slug}\n\n",
        "Fork of canqiang/casmi26-e006-window-40-ice-fallback-true (LB 0.440; credits there). Added: "
        + ("; ".join(notes) or "nothing (control copy)") + ".\n"] + attribution})
    src_meta = json.load(open(args.src_meta))
    datasets = ([d for d in src_meta.get("dataset_sources", []) if d] + ours_ds + ms_ds + pseudo_ds + pc_ds
                + [d for d in e1_ds if d not in pc_ds])
    if args.bio_src in ("sergiomalv", "none"):  # на месте датасета prvsiyan (find() возьмёт короткий путь — не оба)
        old = BIO_DATASETS["prvsiyan"]
        datasets = [BIO_DATASETS["sergiomalv"] if d == old else d for d in datasets
                    if not (d == old and args.bio_src == "none")]
        if args.bio_src == "sergiomalv" and BIO_DATASETS["sergiomalv"] not in datasets:
            raise ValueError(f"--bio-src sergiomalv: в списке датасетов src_meta нет {old} — заменять нечего")
    if args.e2_banks:                           # E2-BANKS: сторонние банки Engine 2 не подключаются (и без --clean)
        datasets = [d for d in datasets if d not in E2BANKS_DROP]
    if args.own_gl and f"{args.user}/casmi-glr" not in datasets:   # OWN-GL: свой раннер GLACIER
        datasets.append(f"{args.user}/casmi-glr")
    if args.own_gl:                             # OWN-GL: чекпойнт — выход нашего кернела, casmi26-glacier прочь
        datasets = [d for d in datasets if d not in OWN_CKPT_DROP]
    if args.own_ice and f"{args.user}/{OWN_ICE_DS}" not in datasets:   # OWN-ICE: свой раннер ICEBERG
        datasets.append(f"{args.user}/{OWN_ICE_DS}")
    if args.own_ice and args.ice_wheels == "simwheels":   # OWN-ICE: casmi26-iceberg прочь (вариант B — ради колёс)
        datasets = [d for d in datasets if d not in OWN_ICE_DROP]
    if args.clean:
        drop = (set(CLEAN_DROP) | (set(PC_OURS_DROP) if args.pc_ours else set())
                | (set(E2OWN_DROP) if args.e2_own_fp else set()) | ({E2OWN_MEGAYAK} if args.e2_nofp_ours else set()))
        datasets = [d for d in datasets if d not in drop]
    elif args.e2_nofp or args.pc_ours or args.pc_e1 or args.e1_own or args.e2_own_fp:
        drop = ((set(E2NOFP_DROP) if args.e2_nofp else set()) | (set(UNUSED_DROP) if args.drop_unused else set())
                | (set(PC_OURS_DROP) if args.pc_ours else set())
                | (set(PC_E1_DROP) if args.pc_e1 else set()) | (set(E1_OWN_DROP) if args.e1_own else set())
                | (set(E2OWN_DROP) if args.e2_own_fp else set()) | ({E2OWN_MEGAYAK} if args.e2_nofp_ours else set()))
        datasets = [d for d in datasets if d not in drop]
    bio = [d for d in datasets if d in BIO_DATASETS.values()]
    if len(bio) > 1:
        raise ValueError(f"два датасета ChEBI / LIPID MAPS: {bio} — find() Engine 2 возьмёт один из них по длине пути")
    kernels = [f"{args.user}/{args.ours_kernel}"] if args.ours_kernel else []
    if args.pc_e1:                              # выходы кернелов обучения S0 / S1 (наши веса; --holdout-models — H)
        kernels += [f"{args.user}/{k}" for k in dict.fromkeys(pc_e1_kernels(args)) if f"{args.user}/{k}" not in kernels]
    if args.e1_own:                             # банк S0 и ранкер E1-lite (наши веса)
        kernels += [f"{args.user}/{k}" for k in dict.fromkeys(args.e1_own) if f"{args.user}/{k}" not in kernels]
        kernels += [f"{args.user}/{k}" for k in e1_bank_kernels(args) if f"{args.user}/{k}" not in kernels]   # --e1-bank
    kernels += [k for k in dict.fromkeys(e2_ks) if k not in kernels]   # --e2-own-fp: FPNet и строки (наши / сокомандника)
    kernels += [k for k in (nofp_ref, bref, banks_ref) if k and k not in kernels]   # строки nofp, бенчмарк, банки E2
    if args.own_gl:                             # OWN-GL: наш экспорт чекпойнта GLACIER
        kernels.append(f"{args.user}/{OWN_CKPT_KERNEL}")
    if args.own_ice:                            # OWN-ICE: наш экспорт чекпойнтов ICEBERG и (вариант A) колёса site с PyPI
        kernels += [f"{args.user}/{k}" for k in (OWN_ICE_CKPT_KERNEL,) + (
            (OWN_ICE_WHEELS_KERNEL,) if args.ice_wheels == "simwheels" else ()) if f"{args.user}/{k}" not in kernels]
    if args.v4b_own:                            # V4B-OWN: бандл k9 (D', R1, ресурсы семейств) — последним
        kernels.append(f"{args.user}/{V4B_OWN_KERNEL}")
    if args.e1_mix:                             # E1-MIX: бандл k9 и / или выход k8a-r (R0) — последними
        kernels += [k for k in e1_mix_kernels(args.e1_mix, args.user) if k not in kernels]
    meta = {
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": f"{args.slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": datasets,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": kernels, "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": args.docker_image}
    if args.e1_own:                             # и без --clean: путь V1FE / v4n не уцелел, банк — только наш S0
        check_e1_own(nb)
    if args.e2_own_fp:                          # и без --clean: FPNet и строки Engine 2 — только из ячейки E2-OWN-FP
        check_e2_own_fp(nb, e2_ks)
    if args.e2_nofp_ours:                       # строки nofp-ранкера — только из ячейки E2-NOFP-OURS
        check_e2_nofp_ours(nb, nofp_ref)
    if args.e2_banks:                           # банки Engine 2 — только наш кернел, ячейка E2-BANKS на месте
        check_e2_banks(nb, meta, banks_ref)
    if args.bench:                              # модели без структур бенчмарка, подмена COMP, маски, проверки, дампы
        check_bench(nb, meta, args)
    if args.own_gl:                             # обёртка casmi26-glacier не подключается (только чекпойнт)
        check_own_gl(nb)
        if set(OWN_CKPT_DROP) & set(meta["dataset_sources"]):
            raise ValueError(f"--own-gl-ckpt: {OWN_CKPT_DROP} всё ещё в dataset_sources")
    if args.own_ice:                            # обёртка casmi26-iceberg не подключается (вариант B — только колёса)
        check_own_ice(nb, meta, args.ice_wheels)
    if args.pin_ahmed_sha:                      # все файлы ahmed сверяются до первого чтения; атрибуция на месте
        check_pin_ahmed_sha(nb, meta)
    if args.e1_det:                             # пересборка до первого использования Engine, лог, assert на единственность
        check_e1_det(nb)
    if args.v4b_own:                            # сторож до AHMED-SHA, ни одного пути к fe_D.pt / ranker_v4b.pkl, MAN бандла
        check_v4b_own(nb, meta, args.user)
    if args.e1_mix:                             # блок после MANIFEST V4B и AHMED-SHA, пины c12-R, V1FE / ранкер варианта
        check_e1_mix(nb, meta, args.e1_mix, args.user)
    if args.clean:
        check_clean(nb, meta, args.user, args.pc_ours, pc_e1=bool(args.pc_e1), bio_src=args.bio_src,
                    e1_own=bool(args.e1_own), e2_own_fp=tuple(e2_ks) or None, e2_nofp_ours=nofp_ref, bench=bref,
                    e2_banks=banks_ref)
    if args.provenance:                         # только ячейка 0; проверки текста ячейки — заново, на окончательном
        prov = provenance_inputs()
        fixes = prov_fixes(args.v4b_own)
        nb["cells"][0]["source"] = (_subst("".join(nb["cells"][0]["source"]), fixes)
                                    + provenance_md(meta, prov, args.v4b_own)).splitlines(keepends=True)
        check_provenance(nb, meta, prov)
        check_pin_ahmed_sha(nb, meta, fixes)
        if args.e1_det:
            check_e1_det(nb)
        if args.v4b_own:
            check_v4b_own(nb, meta, args.user, fixes)
    return nb, meta


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    nb, meta = build(args)
    out = config.artifacts_dir() / "kaggle" / args.out
    out.mkdir(parents=True, exist_ok=True)
    fn = meta["code_file"]
    json.dump(nb, open(out / fn, "w"), ensure_ascii=False, indent=1)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"готово: {out / fn}; ячеек {len(nb['cells'])}; join N {args.join_n}; PairTail {args.pairtail}; "
          f"{args.ours_model} в пробелах {args.ours_gap_beta}"
          + (f"; CLEAN {args.clean}, без Engine 1 {args.no_e1}" + (f" (BASE {args.base_src})" if args.no_e1 else "")
             + f", E2 без FP {args.e2_nofp}; датасетов {len(meta['dataset_sources'])}"
             if (args.clean or args.no_e1 or args.e2_nofp or args.e1_own or args.e2_own_fp) else "")
          + (f"; PubChem — наш канал, калибровка {args.pc_calib or 'нет (пороги предварительные)'}"
             if args.pc_ours else "")
          + (f"; шаг 0: covered-only {args.gl_covered_only}, fill-empty-ours {args.fill_empty_ours}"
             if (args.gl_covered_only or args.fill_empty_ours) else "")
          + (f"; PubChem — канал E006 на наших FPNet ({', '.join(args.pc_e1)})" if args.pc_e1 else "")
          + (f"; ChEBI/LIPID MAPS: {args.bio_src}" if args.bio_src else "")
          + ("; robust" if args.robust else "")
          + (f"; Engine 1 — E1-lite на наших весах ({', '.join(args.e1_own)})" if args.e1_own else "")
          + (f"; банк E1: {e1_bank_label(args)}" if args.e1_own and e1_bank_label(args) else "")
          + (f"; ранкер E1: {args.e1_rank_file}" if args.e1_own and args.e1_rank_file != E1_OWN_FILES[1] else "")
          + (f"; E2 max_depth {args.e2_depth}" if args.e2_depth is not None else "")
          + (f"; E2 — наши FPNet и строки ({', '.join(args.e2_own_fp)})" if args.e2_own_fp else "")
          + (f"; nofp-ранкер E2 — наши строки ({args.e2_nofp_ours})" if args.e2_nofp_ours else "")
          + (f"; банки E2 — наш кернел ({args.e2_banks})" if args.e2_banks else "")
          + ("; модели — H (банк E1 и PubChem)" if args.holdout_models else "")
          + (f"; БЕНЧМАРК {args.bench}" if args.bench else "")
          + (f"; N1A ({'челленджер' if args.n1_joint else 'complement v15'}{', gap guard' if args.ours_gap_beta else ''}"
             + (f", бюджет {args.n1_budget} с" if args.n1_budget is not None else "") + ")" if args.n1a else "")
          + ("; гейт pc465" if args.pc_cand_gate else "")
          + ("; GLACIER — свой раннер casmi-glr и свой экспорт чекпойнта" if args.own_gl else "")
          + (f"; ICEBERG — свой раннер casmi-icr и свой экспорт чекпойнтов, колёса: {args.ice_wheels}"
             if args.own_ice else "")
          + ("; пины sha256 всех файлов ahmed (scripts/ahmed_sha.json)" if args.pin_ahmed_sha else "")
          + ("; E1-DET: аддукт объединённого спектра E1 — первый максимум" if args.e1_det else "")
          + (f"; V4B-OWN: D' и R1 из {args.user}/{V4B_OWN_KERNEL}"
             + ("" if v4b_own_pins(args.user)[1] else " (DRAFT: нет пина k9)") if args.v4b_own else "")
          + (f"; E1-MIX {args.e1_mix}" + (" (DRAFT: нет пинов c12-R)" if None in e1_mix_pins(args.e1_mix, args.user)[0]
                                          .values() else "") if args.e1_mix else "")
          + (f"; PROVENANCE: {len(prov_refs(meta))} inputs" if args.provenance else "")
          + (f"; ключи дампа: {args.dump_keys}" if args.dump_keys else ""))


if __name__ == "__main__":
    main()
