# Вендор: подмножество ms-pred (GLACIER) и LinSATNet

Сторонний код под лицензией MIT, скопирован **без изменений** (сверка — sha256 ниже и тест
`tests/test_glft_model.py::test_vendor_is_verbatim_and_loaded_from_vendor`). Свои замены пакетов, которых нет на Kaggle
или которые не нужны на пути GLACIER (DGL, torch_scatter, pygmtools, pytorch_lightning), — в `casmi/glft/msp.py`, код
вендора их не содержит.

| источник | URL | коммит | лицензия |
|---|---|---|---|
| ms-pred (Goldman, Wang, Coley et al.; GLACIER — Wang, Wang, Coley 2026, arXiv:2606.29161) | https://github.com/coleygroup/ms-pred | `708148c2a8eb0c32120644436fefd2fe90cd2214` (24.09.2026) | MIT, «Copyright (c) 2023 Samuel Goldman» — `LICENSE-ms-pred` |
| LinSATNet (Wang et al., ICML 2023), v0.1.3 | https://github.com/Thinklab-SJTU/LinSATNet | `bf4a44a6b0f5aa241dfb1a623426c573378e9aa2` (12.04.2024) | MIT, «Copyright (c) 2023 Thinklab@SJTU» — `LICENSE-LinSATNet` |

Из ms-pred взяты только модули, которые импортирует путь GLACIER (`glacier/joint_model.py`, `glacier/dataset.py` и их
зависимости внутри пакета: `common`, `nn_utils`, `graphormer`, `magma/fragmentation.py`, `iceberg/dag_data.py`,
`iceberg/graph_mutate.py`). Каталоги `glacier`, `iceberg`, `magma` в ms-pred без `__init__.py` — так и оставлены.
Чекпойнт (официальный MassSpecGym, `GLACIER_checkpoint.zip`, sha256 `5a47cecc…db11`) в репозиторий не входит.

| файл | sha256 | байт |
|---|---|---|
| `LinSATNet/__init__.py` | `b10da845c3f037cf878878855d649213ab4d50bfbaa7825e41ed1a1257949d4d` | 378 |
| `LinSATNet/linsat.py` | `bfab13071ceb17c4cd78b1906ae5458e85cf78c9ee4951d4f5c0027fb2cd9455` | 30164 |
| `ms_pred/__init__.py` | `057cf590e26a1fb715a5a186d1e3dc025682b8952c599a10718a15c3cb18d5c0` | 255 |
| `ms_pred/common/__init__.py` | `462d78b5ad0630c8ca4fd7541d2977d6b44f0caf93e1afbf88aa483185cf2171` | 369 |
| `ms_pred/common/chem_utils.py` | `0d269101cb1dea8f05db5a1732e528c498b31469772e8cab579381c1eb96dd18` | 25156 |
| `ms_pred/common/denoising_utils.py` | `8188a97eb35923329a74f3ff68abd516df347a02b080eaf80685931216b3dcf9` | 3390 |
| `ms_pred/common/fingerprint.py` | `20b1ce3c4b39264b33c96b7572c8b06afdf7f13aae62a48580186fc6d1cfc521` | 1607 |
| `ms_pred/common/misc_utils.py` | `8242144d4cfd9eaf4ee7938549395c47c6cff018163ce127f00749f1f1c93131` | 94387 |
| `ms_pred/common/parallel_utils.py` | `1f8256287f8321cc50492ac460523fa122cf4a7934727f53c34d31aa434bd9fa` | 13231 |
| `ms_pred/common/plot_utils.py` | `54c1273e35b675b0a2b97c439d21f08bbb4f04138a92a3d8846605644b5adc70` | 16167 |
| `ms_pred/common/splitter.py` | `a978338cd8fd4c3c73264a9005f86b255fe0a875665e08c8187af5a174bdff22` | 2582 |
| `ms_pred/glacier/dataset.py` | `3e21c91b0594e9c80d0de9e49c13d2766b3d143d33ade6c22a2b455a38b3bf82` | 45338 |
| `ms_pred/glacier/joint_model.py` | `bde7e581197f13342cbc0857b1834f8856e178de275e8f84077ef35f533924a1` | 74684 |
| `ms_pred/graphormer/__init__.py` | `58976bbf468133d239b035ba2d4cb5fa166935947dc8130a6ef4d9689ae1294f` | 345 |
| `ms_pred/graphormer/graphormer_graph_encoder.py` | `45d754fd98f698ce02e931a8de863957fa6878fd4f8a0d9d943731d7ec233124` | 6713 |
| `ms_pred/graphormer/graphormer_graph_encoder_layer.py` | `b90a062ec3ceeebc7026d3802d777ab69b5603cffd9787f641fe1f581bd9ff70` | 3481 |
| `ms_pred/graphormer/graphormer_layers.py` | `1670546071c883b35101b3d1482086c1c6756f0fdf51d3a0123135fd5753220b` | 5776 |
| `ms_pred/graphormer/multihead_attention.py` | `0a41ac729321b608c27e8fc21bce24bce9a11b25dee6b0057f091841fd7b1d39` | 2324 |
| `ms_pred/iceberg/dag_data.py` | `a055f3304261a7499d708802abdac691884f39292bfbc01b6d4f54cb4bdb99ee` | 35142 |
| `ms_pred/iceberg/graph_mutate.py` | `d9f4d5f2640f6f6c73f2cb593fc4316a54547f0fbfe0b906d833f2dfd22287cd` | 9042 |
| `ms_pred/magma/fragmentation.py` | `fbd2d6f2732538e79701a2218e9b1a4b562f448954f48ff2a87f3db08c274456` | 27561 |
| `ms_pred/nn_utils/__init__.py` | `05459ffbc387988abbeb4fe6f3ceca2f5309d97242a7b5c2aeedb017d7677e7d` | 363 |
| `ms_pred/nn_utils/base_hyperopt.py` | `103cfd379fec241e0b1cc4544f57c46fbc5b3304c75ba8f8c24f32cbb4a0d0c2` | 4189 |
| `ms_pred/nn_utils/dgl_graph_ops.py` | `2cbfa83c5c29ac5debf08621fdf3e90e163d9baf15e659f3f93db5d2ad588417` | 18483 |
| `ms_pred/nn_utils/dgl_modules.py` | `6d69f41feea43f83c1204ba7ef1b95df7b7bd99ff25e9f2072fd3153b675cd8a` | 22733 |
| `ms_pred/nn_utils/form_embedder.py` | `69f0f4c0da08e54df4655ce5cb6e6176beb9fc54e12da96ad9c390d1d4865b0c` | 10406 |
| `ms_pred/nn_utils/mol_graph.py` | `56b1bb8e3492f99c71013243faf6c42449a257bf1aed38c4927b6e9a9e57408f` | 10157 |
| `ms_pred/nn_utils/nn_utils.py` | `777ddd197d779ba07ec20f249de659606bf34ef58887059f7fe962eed7ea1548` | 40132 |
| `ms_pred/nn_utils/transformer_layer.py` | `048e1de03d0012abfa30c8e9a838504d16ef47bca306f559bd4c89c1641fa118` | 29507 |
| `ms_pred/nn_utils/tune_utils.py` | `e3cb17ded49488dfc05ef5dc8bd77908b7d6d46f497a245b615e2e2b58127593` | 3596 |
