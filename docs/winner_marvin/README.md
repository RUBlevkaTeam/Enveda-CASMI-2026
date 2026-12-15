# Разбор решения 1-го места (MarvinTMB, private 0.509 / public 0.529)

Источник: github.com/CarsonBurke/casmi, тег `v13-winning-submission` (коммит 4f4a5b34e), MIT.
Код читался без запуска (клон для чтения в /mnt/raid/ashot/casmi/third_party_ro/marvin_casmi).
Числа в файлах взяты из results/2026-W*.md и кода победителя (ссылки file:line); private-скоров в его журналах нет.

Победный путь: kaggle/v13_v8contract/casmi_arm_v13_v8contract.py →
Stage A (kaggle/writer/w1.py: каталог PubChem∪COCONUT∪LOTUS ±10 ppm, inverse-модель, LightGBM lambdarank, guided-генерация, de novo writer) →
Stage B (scripts/v8_release/run_v8_stage.py: 5 физических движков + Arm1/Arm2, configs/v13_v8contract_cleanlib_bundle.json).

- [A_retrieval_ranker.md](A_retrieval_ranker.md) — база, ретривал, inverse-модель, ранкер, генерация, вход
- [B_denovo_writer.md](B_denovo_writer.md) — de novo writer, PMI, вставка в топ-25
- [C_forward_models.md](C_forward_models.md) — forward-модели фрагментации, absent-peak, Latent-CE
- [D_isoformer_treecross.md](D_isoformer_treecross.md) — IsoFormer, TreeCross, TTA, SwapGuard
- [E_decision_validation.md](E_decision_validation.md) — Arm1/Arm2, фит, валидация, хронология, Kaggle-инженерия
