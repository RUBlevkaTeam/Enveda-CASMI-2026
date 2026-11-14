# Публикация финалов: инвентарь входов, кода и лицензий (14.11, к сроку 25.11)

Ничего не опубликовано. Открытие любого датасета или ноутбука — только с согласия пользователя (план: собрать приватно к 25.11,
открыть к 30.11). Финалы ещё не выбраны (пользователь 10.11: «о финалах пока не думать»), поэтому здесь обе живые линии.

## Что требуют правила (docs/rules-forum-2026-11-04.md)

- **Внешние данные и модели** допустимы, если публично и бесплатно доступны всем (§6, Code Requirements). Значит, **каждый наш
  датасет или кернел, который финал читает как вход, должен быть публичным** к концу соревнования.
- **Данные соревнования** (§4, CC BY-NC 4.0): их нельзя передавать неучастникам. Публичный датасет видят все → **в публикуемом не должно
  быть копий train** (спектров, строк train.parquet). Код и модели можно. Признаки и банки, построенные из train, проверяются отдельно.
- **Код** (§3.6.c): открытый код в решении — только под OSI-лицензиями без запрета коммерческого использования. Опубликованное на
  Kaggle считается выпущенным под OSI-лицензией (§3.6.a–b).
- **Победителю** (§2.8, §5): MIT для своего кода, код обучения и инференса, описание среды и метода. Входы с несовместимой лицензией
  из обязательства исключены.

## Линия F — форк zz3t3rn41 v2 (0.487) ± наш слой MSNet

### Сторонние входы (проверено 14.11 через `kaggle datasets metadata`: все публичны)

| датасет | лицензия на странице | заметка |
|---|---|---|
| samartalwar/casmi-2026-spectral-library-massbankharmonized | CC BY-NC-SA 4.0 | NC: пользоваться можно, в MIT-обязательство не входит |
| sanpier/casmi-spectrum-model-v1 | Apache-2.0 | |
| dmitriigluzdov/casmi26-fold-safe-fpnet | other | уточнить текст лицензии на странице |
| dmitriigluzdov/casmi26-natural-product-knowledge-table | other | уточнить |
| dmitriigluzdov/casmi26-natural-product-panel-benchmark | other | уточнить |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | other | допуск ранее (compliance 10-15: код сборки опубликован) |
| dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | CC BY-NC-SA 4.0 | NC |
| bgunshui/casmi26-scorer-v2-model | **unknown** | **риск:** лицензия не указана — спросить автора или найти в ноутбуке |
| takumuhata/casmi26-extlib | CC0 | |
| nakhun/casmi26-extlib2 | **не указана** | только во форке Version 55 (§105); **риск** как у bgunshui / sanpier |
| sanpier/catalogue-experiment-saner | **unknown** | **риск:** то же |
| qwertykeypadapple/casmi26-lotus-candidates | CC0 | |
| metric/rdkit-2026-3-3-wheel | unknown | колесо от организаторов (метрика), BSD RDKit |

Код самого ноутбука — форк публичного ноутбука; лицензия авторов цепочки (zz3t3rn41 → popwenman → … → bgunshui) — сверить на
страницах ноутбуков так же, как 25.10 для N1 / pc465 (там стояло Apache 2.0).

### Наши входы — только если финалом будет форк с нашим слоем

| вход | содержимое | train внутри? | что сделать |
|---|---|---|---|
| kratosyan/casmi-msfuse-assets | `msf_fp_bits.npy` (41 КБ), `msf_fpnet_H.pt` (199 МБ, FPNet Engine 1), `msf_pkg/casmi/e1/*` (код ahmed, MIT, лицензия приложена) | нет: веса модели и код; `msf_fp_bits.npy` — выбор битов | проверить происхождение `msf_fpnet_H.pt` (наше переобучение кодом ahmed, MIT) и приложить NOTICE |
| kratosyan/casmi-code-gnn | пакет casmi (наш код) | нет | приложить LICENSE (MIT), README; убрать модули, не нужные инференсу |
| kratosyan/casmi-msnet-dann | `msnet_f0.pt` (MSNet, обучен на train + декоях PubChem) | нет (веса) | NOTICE: данные обучения, PubChem |
| kratosyan/casmi-code-dreams | casmi + `dreams_port.py`, DREAMS_LICENSE (MIT), NOTICE | нет | то же, что code-gnn |
| kratosyan/casmi-msnet-dreams | `msnet_f0.pt` (DreaMS-MSNet; сейчас пробная v1) | нет (веса) | NOTICE уже есть (CC BY 4.0 DreaMS); заменить v1 на настоящую модель |

Ставить в один финал можно только одну пару «код + модель» (MSNET_DS в `scripts/make_lb_probe.py`).

## Линия A — A0 / A0xl (0.448–0.450)

### Сторонние входы (все публичны 14.11)

ahmedberatozer/casmi26-fpnet-full1, -pubchem-tier, -v2-pool, -v3-models, -v4b-models (лицензия на странице «other»; код обучения ahmed — MIT,
compliance 10-15), dmitriigluzdov/casmi26-pubchem-popularity-prior, takumuhata/casmi26-extlib (CC0),
samartalwar/…-massbankharmonized (CC BY-NC-SA 4.0), metric/rdkit-2026-3-3-wheel.

### Наши входы (все сейчас приватные)

| вход | содержимое | train внутри? | что сделать |
|---|---|---|---|
| kratosyan/casmi-code | пакет casmi | нет | LICENSE MIT, README |
| kratosyan/casmi-artifacts | модели LightGBM (A3, A4P — текстовые дампы) | нет (модели) | — |
| kratosyan/casmi-static | `structures.parquet` (14 МБ), `morgan2048(_taut).npy` (2×781 МБ), `fp_keys`, `lit`, `pmid_by_ik14`, `coconut` | **да, частично:** `structures.parquet` и fp — это структуры train (SMILES / ключи / биты), не спектры | **главный риск:** решить, считается ли список структур train «копией данных соревнования». Безопасный путь — пересобрать пул из публичных источников или хранить только биты без SMILES и проверить, что инференс это переживёт |
| kratosyan/rdkit-wheel | колесо RDKit cp312 | нет | BSD — приложить LICENSE |
| kratosyan/casmi-glr, casmi-icr | наш код + vendor ms-pred (MIT) и LinSATNet (MIT), лицензии приложены | нет | — |
| кернел casmi-train-a4ptrain | модели A4R (дампы) | нет | кернел сделать публичным вместе с входами |
| кернел casmi-e2banks | банки COCONUT (CC0) / ChEBI / LIPID MAPS (CC BY 4.0) из официальных файлов | нет | — |
| кернел casmi-e2rows-ob | строки ранкера Engine 2: признаки запросов из структур фолда 0 train | **проверить:** признаки, построенные по спектрам train | решить по правилу «признаки из train — проверить отдельно»; при сомнении — не публиковать линию A с этим входом |
| кернелы casmi-glacier-ckpt, casmi-iceberg-ckpt | веса ICEBERG / GLACIER (ms-pred, MIT), лицензии приложены | нет | — |
| кернел casmi-sim-wheels | колёса зависимостей с их лицензиями | нет | — |

## Шаг 1 сделан 14.11: тексты лицензий в описаниях датасетов

- dmitriigluzdov/casmi26-fold-safe-fpnet: код обучения и оценки Apache-2.0, добавленные помощники Apache-2.0.
- dmitriigluzdov/…-natural-product-knowledge-table, …-panel-benchmark, …-pubchem-popularity-prior: помощники Apache-2.0; данные
  LOTUS CC BY 4.0, MassBank / MoNA / GNPS — лицензии по записям (CC BY 4.0 и т.п.), **NPAtlas — CC BY-NC 4.0** (некоммерческая часть,
  в MIT-обязательство не входит).
- ahmedberatozer/casmi26-fpnet-full1: только веса, код — MIT-пакет `casmi` из casmi26-v4b-models; v4b-models: код MIT, сторонний код со
  своими лицензиями (порт DreaMS — MIT).
- **bgunshui/casmi26-scorer-v2-model и sanpier/catalogue-experiment-saner: лицензии нет ни в метаданных, ни в описании.** Оба —
  входы форка 0.487. По §6 вход допустим, если публично и бесплатно доступен (лицензия не требуется явно), но для MIT-обязательства
  победителя и «стандарта разумности» это слабое место. Варианты: найти лицензию в ноутбуке автора (bgunshui scorer train / sanpier),
  спросить в комментарии к датасету (публичное действие — только с согласия пользователя), или финал без этих входов.

## Шаги до 25.11 (без публикации)

1. ~~Сверить лицензии «other» / «unknown»~~ — сделано (выше); открыто: bgunshui scorer-v2 и sanpier catalogue без лицензии.
2. Сверить лицензии ноутбуков цепочки форка (как 25.10).
3. В каждый наш датасет — LICENSE (MIT для нашего кода), NOTICE (происхождение данных и весов), короткий README.
4. Решение по `casmi-static/structures.parquet` и `casmi-e2rows-ob` (линия A): либо обоснование допуска, либо пересборка без train.
5. Список «что открыть» для выбранных финалов — пользователю на согласие; открыть к 30.11.
