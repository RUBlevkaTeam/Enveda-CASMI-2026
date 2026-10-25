# Вендор раннера ICEBERG `icr`: подмножество ms-pred

Сторонний код под лицензией MIT, без изменений. Это замыкание пути инференса ICEBERG (FragGNN + IntenGNN +
JointModel) внутри пакета `ms_pred`; всё остальное, что нужно пути (DGL, torch_scatter, заглушки необязательных пакетов,
пустые модули вместо `plot_utils` / `tune_utils` / `base_hyperopt`), — наш код в `src/casmi/icr` (`dglsub.py`,
`tscatter.py`, `stubs.py`, `loader.py`), в вендор он не входит.

| источник | URL | коммит | лицензия |
|---|---|---|---|
| ms-pred (Goldman, Wang, Coley et al.; ICEBERG — Goldman, Li, Coley, Anal. Chem. 2024) | https://github.com/coleygroup/ms-pred | `708148c2a8eb0c32120644436fefd2fe90cd2214` | MIT, «Copyright (c) 2023 Samuel Goldman» — `LICENSE-ms-pred` |

**Как устроено дерево** (`docs/icr-design.md` §1.1, `docs/icr-spec.md` §2.6):

- 17 файлов, общих с вендором GLACIER, — пофайловые относительные симлинки на `src/casmi/glft/vendor/ms_pred`
  (`LICENSE-ms-pred` — симлинк на `src/casmi/glft/vendor/LICENSE-ms-pred`). Сам `glft/vendor` не меняется: через
  симлинк `glr/vendor` он входит в датасет casmi-glr, и любая правка там меняет его манифест.
- 4 новых файла пути ICEBERG (`iceberg/gen_model.py`, `iceberg/inten_model.py`, `iceberg/joint_model.py`,
  `magma/run_magma.py`) — побайтные копии файлов коммита 708148c2, концы строк LF.
- В `iceberg/` и `magma/` нет `__init__.py`, как в ms-pred: это пакеты-пространства имён.
- `common/plot_utils.py`, `nn_utils/tune_utils.py` и `nn_utils/base_hyperopt.py` не поставляются: на пути инференса
  они не нужны (рисование, тюнинг через ray). Вместо них загрузчик подставляет пустые модули-плейсхолдеры из
  `stubs.py` (у `plot_utils` — три функции-пустышки `plot_*`, которые реэкспортирует `ms_pred.common`), помеченные
  `__icr_placeholder__` (`docs/icr-design.md` §2.4).
- В датасете casmi-icr симлинки разыменованы: там лежат обычные файлы с теми же sha256.

Сверка — `tests/test_icr_vendor.py`: таблица ниже равна sha256 и размерам файлов на диске, симлинки побайтно равны
`glft/vendor`, новые файлы — пинам `docs/icr-design.md` §1.1. Пути — относительно `src/casmi/icr/vendor`.

| файл | sha256 | байт | в репозитории |
|---|---|---|---|
| `LICENSE-ms-pred` | `611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c` | 1071 | симлинк → `glft/vendor` |
| `ms_pred/__init__.py` | `057cf590e26a1fb715a5a186d1e3dc025682b8952c599a10718a15c3cb18d5c0` | 255 | симлинк → `glft/vendor` |
| `ms_pred/common/__init__.py` | `462d78b5ad0630c8ca4fd7541d2977d6b44f0caf93e1afbf88aa483185cf2171` | 369 | симлинк → `glft/vendor` |
| `ms_pred/common/chem_utils.py` | `0d269101cb1dea8f05db5a1732e528c498b31469772e8cab579381c1eb96dd18` | 25156 | симлинк → `glft/vendor` |
| `ms_pred/common/denoising_utils.py` | `8188a97eb35923329a74f3ff68abd516df347a02b080eaf80685931216b3dcf9` | 3390 | симлинк → `glft/vendor` |
| `ms_pred/common/fingerprint.py` | `20b1ce3c4b39264b33c96b7572c8b06afdf7f13aae62a48580186fc6d1cfc521` | 1607 | симлинк → `glft/vendor` |
| `ms_pred/common/misc_utils.py` | `8242144d4cfd9eaf4ee7938549395c47c6cff018163ce127f00749f1f1c93131` | 94387 | симлинк → `glft/vendor` |
| `ms_pred/common/parallel_utils.py` | `1f8256287f8321cc50492ac460523fa122cf4a7934727f53c34d31aa434bd9fa` | 13231 | симлинк → `glft/vendor` |
| `ms_pred/common/splitter.py` | `a978338cd8fd4c3c73264a9005f86b255fe0a875665e08c8187af5a174bdff22` | 2582 | симлинк → `glft/vendor` |
| `ms_pred/iceberg/dag_data.py` | `a055f3304261a7499d708802abdac691884f39292bfbc01b6d4f54cb4bdb99ee` | 35142 | симлинк → `glft/vendor` |
| `ms_pred/iceberg/gen_model.py` | `f2091cd6757139e1f38b3183cd691c8b6aad8c62f9b0a904b15a55b6ba59f4b6` | 34130 | новый файл |
| `ms_pred/iceberg/inten_model.py` | `75d3d0534d213518a35d0cd9d4ee4d3f398f0b1518e2f5083491eba1a6cd572d` | 33766 | новый файл |
| `ms_pred/iceberg/joint_model.py` | `6db7008dcd16dd545a19a80350f3de925b3e8bab614c387810924cc5fd601034` | 7769 | новый файл |
| `ms_pred/magma/fragmentation.py` | `fbd2d6f2732538e79701a2218e9b1a4b562f448954f48ff2a87f3db08c274456` | 27561 | симлинк → `glft/vendor` |
| `ms_pred/magma/run_magma.py` | `a2d3b71b17aa9eb781b35f06532c55cbff9327e628cb4114bec8d92913c34222` | 22485 | новый файл |
| `ms_pred/nn_utils/__init__.py` | `05459ffbc387988abbeb4fe6f3ceca2f5309d97242a7b5c2aeedb017d7677e7d` | 363 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/dgl_graph_ops.py` | `2cbfa83c5c29ac5debf08621fdf3e90e163d9baf15e659f3f93db5d2ad588417` | 18483 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/dgl_modules.py` | `6d69f41feea43f83c1204ba7ef1b95df7b7bd99ff25e9f2072fd3153b675cd8a` | 22733 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/form_embedder.py` | `69f0f4c0da08e54df4655ce5cb6e6176beb9fc54e12da96ad9c390d1d4865b0c` | 10406 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/mol_graph.py` | `56b1bb8e3492f99c71013243faf6c42449a257bf1aed38c4927b6e9a9e57408f` | 10157 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/nn_utils.py` | `777ddd197d779ba07ec20f249de659606bf34ef58887059f7fe962eed7ea1548` | 40132 | симлинк → `glft/vendor` |
| `ms_pred/nn_utils/transformer_layer.py` | `048e1de03d0012abfa30c8e9a838504d16ef47bca306f559bd4c89c1641fa118` | 29507 | симлинк → `glft/vendor` |

Чекпойнты ICEBERG (официальные MassSpecGym `msg_all`, наш экспорт — кернел `kratosyan/casmi-iceberg-ckpt`) в
репозиторий не входят; их пины — `src/casmi/icr/pins.py`.
