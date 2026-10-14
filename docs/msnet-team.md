# MSNet: обучение на GPU Kaggle под аккаунтами команды

MSNet (`src/casmi/msnet.py`, `src/casmi/msnet_train.py`) — модель «все спектры молекулы → выбор правильного изомера»:
ствол FPNet для каждого спектра, агрегатор по 1–4 спектрам, би-энкодер «спектры ↔ кандидат» с InfoNCE против ≤31
изомера той же формулы + BCE по битам Morgan. Одна сессия Kaggle = 2×T4 = 2 задания параллельно, ~4 ч.

Пробный прогон (300 тыс. спектров, 6 мин): MRR правильной структуры среди изомеров 0.695 (top-1 55%); контроль приора
(спектры чужой молекулы) 0.18 при случайном 0.17 — сеть различает изомеры по спектру. Для сравнения: FPNet, полное
обучение, 0.723–0.735 (по одному спектру).

## Сетка первой недели (фолд 0 у всех — сравнимо)

| кто | задание 1 (карта 0) | задание 2 (карта 1) |
|---|---|---|
| kratosyan (запущено 14.10) | `g_a_base`: базовый | `g_b_noise`: `--noise-peaks 32` |
| kartu72 | `g_c_con4`: `--contrast 4` | `g_d_con025`: `--contrast 0.25` |
| boyjayy | `g_e_big`: `--cfg {"d":384,"layers":6,"ff":1536,"head_hidden":2048}` | `g_f_s1`: `--spectra 1` (контроль: один спектр) |
| hyketle (нужен доступ к датасетам) | `g_g_set`: `--cfg {"set_layers":4,"emb":512}` | `g_h_lr`: `--lr 2e-4` |

Строка JOBS для каждого (вставить вместо строки `JOBS = [...]` в начале `run.py`):

```python
# kartu72
JOBS = [{'folds': [0], 'args': '--hours 3.8 --epochs 60 --contrast 4', 'out': 'g_c_con4'}, {'folds': [0], 'args': '--hours 3.8 --epochs 60 --contrast 0.25', 'out': 'g_d_con025'}]
# boyjayy
JOBS = [{'folds': [0], 'args': '--hours 3.8 --epochs 60 --cfg {"d":384,"layers":6,"ff":1536,"head_hidden":2048}', 'out': 'g_e_big'}, {'folds': [0], 'args': '--hours 3.8 --epochs 60 --spectra 1', 'out': 'g_f_s1'}]
# hyketle
JOBS = [{'folds': [0], 'args': '--hours 3.8 --epochs 60 --cfg {"set_layers":4,"emb":512}', 'out': 'g_g_set'}, {'folds': [0], 'args': '--hours 3.8 --epochs 60 --lr 2e-4', 'out': 'g_h_lr'}]
```

В `--cfg` JSON без пробелов: аргументы делятся по пробелам.

## Как запустить

1. Открыть кернел `kratosyan/casmi-msnet-grid` (к нему нужен доступ: владелец добавляет вас в Share) → **Copy & Edit**.
   Без доступа к кернелу: New Notebook → File → Import / или вставить `run.py` из `artifacts/kaggle/casmi-msnet-grid/run.py`
   в новый Script, тип Python.
2. Input: датасеты `kratosyan/casmi-code` и `kratosyan/casmi-fpnet-data` (доступ уже открыт kartu72, boyjayy).
3. Settings: Accelerator **GPU T4 ×2**, Internet off.
4. Заменить строку `JOBS = ...` своей (см. выше).
5. **Save Version → Save & Run All (Commit)**. Сессия ~4 ч, считается в недельную квоту GPU (30 ч).
6. Поделиться кернелом с `kratosyan` (Share → collaborator), чтобы забрать модели и `history_f0.json` из вывода.

## Что смотреть в логе

Строки `fold 0 epoch N: ...`: главное — `iso_mrr_emb` (все структуры), `pub_iso_mrr_emb` (публичные, ближе к скрытому
тесту), `iso_mrr_shuf` должен оставаться около `iso_mrr_rand` (~0.17), иначе сеть учит приор, а не спектр.
Чекпоинт сохраняется по лучшему `iso_mrr_emb` (EMA-веса).

## Дальше

Лучший конфиг → фолды 1–3 (модели для ансамбля и OOF) → встраивание в E006: `λ·z(MSNet)` в перестановке групп одной
формулы рядом с GLACIER; проверка на псевдотесте (`scripts/pseudo_eval.py`) и одним сабмитом. Критерий остановки
направления: нет роста MRR среди изомеров хотя бы до 0.76 на публичных структурах после первой недели.
