"""Учебный ноутбук «Градиентный бустинг на пальцах и на нашей модели A4Q» → gradient_boosting_explained.ipynb.

Запуск: python notebooks/learn/build_gb.py
        jupyter nbconvert --execute --to notebook --inplace notebooks/learn/gradient_boosting_explained.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# Градиентный бустинг: от одного дерева до нашего ранкера A4Q

План:
1. **Дерево решений.** Что это и как оно делает предсказание.
2. **Бустинг вручную.** Деревья учатся по очереди, каждое исправляет ошибки предыдущих.
3. **Откуда слово «градиентный».** Остатки = градиент ошибки.
4. **LightGBM делает то же самое**, только быстро и умно.
5. **Ранжирование (lambdarank).** Учим не «число», а «кто выше в списке».
6. **Наша модель A4Q изнутри.** Деревья, признаки, разложение скора на вклады признаков.
7. **Ансамбль из 12 моделей.** Зачем усреднять.
""")

code("""
import json, os, glob
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
plt.rcParams['figure.dpi'] = 110
ROOT = next(p for p in ['.', '..', '../..'] if os.path.isdir(os.path.join(p, 'artifacts', 'models')))
rng = np.random.default_rng(0)
""")

md("""
## 1. Дерево решений

Задача-игрушка: по одному числу `x` предсказать `y`. Истинная зависимость — волна (синус) плюс шум.

**Дерево решений** задаёт вопросы вида «`x < 3.1`?» и в каждом листе отвечает одним числом — средним `y` попавших туда точек.
Самое простое дерево — **пень** (stump): один вопрос и два листа. Порог выбирается так, чтобы ошибка (сумма квадратов отклонений) была минимальной.
""")
code("""
x = np.sort(rng.uniform(0, 10, 200))
y = np.sin(x) + 0.3 * rng.normal(size=x.size)

def fit_tree(x, r, depth=1, min_leaf=5):
    \"\"\"Дерево глубины depth на остатках r: перебираем пороги, берём лучший по сумме квадратов; рекурсивно.\"\"\"
    if depth == 0 or x.size < 2 * min_leaf:
        return {'value': r.mean()}
    best = None
    for t in np.unique(x)[min_leaf:-min_leaf]:
        L, R = r[x < t], r[x >= t]
        err = ((L - L.mean()) ** 2).sum() + ((R - R.mean()) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, t)
    if best is None:
        return {'value': r.mean()}
    t = best[1]
    return {'thr': t, 'left': fit_tree(x[x < t], r[x < t], depth - 1, min_leaf),
            'right': fit_tree(x[x >= t], r[x >= t], depth - 1, min_leaf)}

def predict_tree(tree, x):
    if 'value' in tree:
        return np.full(x.shape, tree['value'])
    return np.where(x < tree['thr'], predict_tree(tree['left'], x), predict_tree(tree['right'], x))

stump = fit_tree(x, y, depth=1)
deep3 = fit_tree(x, y, depth=3)
print('пень: вопрос «x <', round(stump['thr'], 2), '?»  левый лист =', round(stump['left']['value'], 2),
      ' правый лист =', round(stump['right']['value'], 2))
grid = np.linspace(0, 10, 500)
plt.figure(figsize=(9, 3.2))
plt.scatter(x, y, s=8, c='gray', label='данные')
plt.plot(grid, predict_tree(stump, grid), lw=2, label='пень (глубина 1)')
plt.plot(grid, predict_tree(deep3, grid), lw=2, label='дерево глубины 3 (8 листьев)')
plt.legend(); plt.title('Одно дерево — ступенчатая функция'); plt.show()
""")
md("""
Одно дерево даёт **ступеньки**. Глубокое дерево подгоняется точнее, но начинает запоминать шум.
Идея бустинга: вместо одного большого дерева взять **много маленьких**, обучаемых по очереди.
""")

md("""
## 2. Бустинг вручную

Алгоритм:
1. Начинаем с константы: `F₀ = среднее(y)`.
2. Считаем **остатки** — где мы ошибаемся: `r = y − F`.
3. Учим маленькое дерево предсказывать **остатки** (а не `y`!).
4. Добавляем его с маленьким шагом: `F ← F + η · дерево(x)`, где `η` — **learning rate** (скорость обучения).
5. Повторяем сотни раз.

Каждое новое дерево исправляет то, что не получилось у предыдущих.
""")
code("""
idx = rng.permutation(x.size)
tr, va = np.sort(idx[:150]), np.sort(idx[150:])          # обучение и проверка (отложенные точки)

def boost(x, y, n_trees=200, lr=0.1, depth=2):
    F0 = y.mean()
    trees, F = [], np.full(x.shape, F0)
    for _ in range(n_trees):
        r = y - F                                          # остатки = где ошибаемся
        t = fit_tree(x, r, depth=depth)
        trees.append(t)
        F = F + lr * predict_tree(t, x)
    return F0, trees

def predict_boost(F0, trees, x, lr=0.1, k=None):
    F = np.full(x.shape, F0)
    for t in trees[:k]:
        F = F + lr * predict_tree(t, x)
    return F

F0, trees = boost(x[tr], y[tr], n_trees=200, lr=0.1, depth=2)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
ax[0].scatter(x[tr], y[tr], s=8, c='gray')
for k in (1, 5, 20, 200):
    ax[0].plot(grid, predict_boost(F0, trees, grid, k=k), lw=1.8, label=f'{k} деревьев')
ax[0].legend(); ax[0].set_title('Сумма деревьев постепенно повторяет волну')
mse = lambda a, b: float(((a - b) ** 2).mean())
ks = range(1, 201)
ax[1].plot(ks, [mse(predict_boost(F0, trees, x[tr], k=k), y[tr]) for k in ks], label='ошибка на обучении')
ax[1].plot(ks, [mse(predict_boost(F0, trees, x[va], k=k), y[va]) for k in ks], label='ошибка на проверке')
ax[1].set_xlabel('число деревьев'); ax[1].legend(); ax[1].set_title('Ошибка по мере добавления деревьев')
plt.tight_layout(); plt.show()
""")
md("""
- После 1 дерева — грубая ступенька, после 20 — уже похоже на волну, после 200 — очень близко.
- **Ошибка на обучении** падает всегда. **Ошибка на проверке** (точки, которых модель не видела) сначала падает, потом перестаёт улучшаться или растёт — это **переобучение**.
- Поэтому число деревьев выбирают **ранней остановкой** (early stopping): учим, пока улучшается ошибка на отложенной части. Так у нас выбраны числа итераций 334–872 у моделей A4Q.

Главные «ручки»:

| параметр | что делает |
|---|---|
| `learning_rate` (η) | размер шага; меньше — точнее, но нужно больше деревьев |
| число деревьев | сколько шагов; выбирается ранней остановкой |
| глубина / число листьев | насколько сложное каждое дерево |
| `min_data_in_leaf` | минимум точек в листе — защита от подгонки под шум |
| `feature_fraction`, `bagging` | каждое дерево видит случайную часть признаков/строк — разнообразие и устойчивость |
""")

md("""
## 3. Откуда слово «градиентный»

Для квадратичной ошибки `L = ½ (y − F)²` производная по предсказанию `∂L/∂F = −(y − F)`.
То есть **остаток `y − F` — это минус градиент ошибки**. Каждое дерево делает шаг «вниз по склону» функции ошибки — отсюда *градиентный* бустинг.

Это позволяет брать **любую** ошибку, лишь бы была производная:
- регрессия: квадратичная ошибка → градиент = остаток;
- классификация (да/нет): log-loss → градиент = `y − вероятность`;
- **ранжирование**: ошибка про *порядок* в списке → градиенты «тянут» правильный ответ вверх (раздел 5).
""")

md("""
## 4. LightGBM делает то же самое

LightGBM — быстрая библиотека бустинга. Обучим её на той же задаче с теми же настройками (деревья по 4 листа = глубина 2, шаг 0.1, 200 деревьев) и сравним с нашей ручной версией.
""")
code("""
params = dict(objective='regression', learning_rate=0.1, num_leaves=4, min_data_in_leaf=5,
              verbose=-1, seed=0, max_bin=255)
bst = lgb.train(params, lgb.Dataset(x[tr, None], y[tr]), num_boost_round=200)
plt.figure(figsize=(9, 3.2))
plt.scatter(x[tr], y[tr], s=8, c='gray')
plt.plot(grid, predict_boost(F0, trees, grid), lw=2, label='наш бустинг (200 деревьев)')
plt.plot(grid, bst.predict(grid[:, None]), lw=2, ls='--', label='LightGBM (200 деревьев)')
plt.legend(); plt.title('Ручной бустинг и LightGBM почти совпадают'); plt.show()
print('ошибка на проверке: наш', round(mse(predict_boost(F0, trees, x[va]), y[va]), 4),
      '| LightGBM', round(mse(bst.predict(x[va, None]), y[va]), 4))
""")
md("""
Почти одно и то же. LightGBM добавляет скорость и «умности»: гистограммы вместо перебора всех порогов, рост дерева по самому выгодному листу, регуляризацию, работу с пропусками (NaN) и т.д.
""")

md("""
## 5. Ранжирование: lambdarank

В нашей задаче важно не «какое число у кандидата», а **кто окажется выше в списке**. Данные устроены группами:
**одна молекула = один запрос (query)**, в нём сотни кандидатов, правильный — один (`label = 1`).

**Lambdarank** (так обучены наши модели) для каждой пары «правильный — неправильный» внутри запроса смотрит,
насколько выросла бы метрика, если поменять их местами, и даёт градиенты:
- правильный кандидат получает толчок **вверх**,
- неправильные, стоящие выше него, — **вниз**,
- сила толчка тем больше, чем сильнее эта перестановка влияет на метрику (наверху списка — сильнее).

Дальше всё как раньше: деревья учатся на этих градиентах. Итоговый **скор** кандидата — просто сумма ответов всех деревьев; по нему сортируем.

Ниже — наша настоящая модель на реальных данных.
""")

md("## 6. Наша модель A4Q изнутри")
code("""
meta = json.load(open(f'{ROOT}/artifacts/models/A4Q.json'))
feats = meta['features']
models = [lgb.Booster(model_file=f'{ROOT}/artifacts/models/{fn}') for fn in meta['files']]
df = pd.read_parquet(f'{ROOT}/artifacts/ltr/rec2fpFPQ/eval_npx_c.parquet')
print(f'моделей в ансамбле: {len(models)}; признаков: {len(feats)}; итераций (деревьев) у моделей: {meta["iterations"]}')
print(f'данные: сплит npx, режим c — {df.molecule_id.nunique()} молекул, {len(df):,} пар «молекула — кандидат»,'
      f' в среднем {len(df) / df.molecule_id.nunique():.0f} кандидатов на молекулу')
""")
md("### Как выглядит одно дерево")
code("""
m0 = models[0]
tree0 = m0.dump_model()['tree_info'][0]['tree_structure']

def show(node, depth=0, maxdepth=3):
    pad = '    ' * depth
    if 'leaf_value' in node:
        print(f'{pad}→ лист: {node["leaf_value"]:+.4f}')
        return
    if depth >= maxdepth:
        print(f'{pad}…')
        return
    print(f'{pad}{feats[node["split_feature"]]} ≤ {node["threshold"]:.3g} ?')
    show(node['left_child'], depth + 1, maxdepth)
    print(f'{pad}иначе:')
    show(node['right_child'], depth + 1, maxdepth)

show(tree0)
""")
md("""
Это первое из сотен деревьев первой модели (показаны верхние 3 уровня). Каждый узел — вопрос про один признак,
каждый лист — маленькая добавка к скору. Видно, что модель первым делом смотрит на самые сильные признаки.
""")

md("### Скор кандидата — сумма деревьев")
code("""
mol = df.groupby('molecule_id').filter(lambda g: g.label.max() == 1).molecule_id.iloc[0]
g = df[df.molecule_id == mol].reset_index(drop=True)
X = g[feats]
true_i = int(g.index[g.label == 1][0])
ks = [1, 10, 50, 100, 200, m0.num_trees()]                 # последнее — все деревья модели
rows = []
for k in ks:
    s = m0.predict(X, num_iteration=k)
    rank = int((s >= s[true_i]).sum())                       # при равных скорах — худшее место (честно)
    rows.append((k, round(float(s[true_i]), 3), rank))
print(f'молекула {mol}: {len(g)} кандидатов')
print(pd.DataFrame(rows, columns=['деревьев', 'скор правильного', 'место правильного']).to_string(index=False))
""")
md("""
С каждым новым деревом скор правильного кандидата меняется, и он поднимается в списке. Это тот же процесс, что в разделе 2, только вместо волны — порядок кандидатов.
""")

md("### Какие признаки важнее всего")
code("""
imp = pd.Series(np.mean([m.feature_importance('gain') for m in models], axis=0), index=feats)
top = (imp / imp.sum()).sort_values(ascending=False).head(15)
top[::-1].plot.barh(figsize=(8, 4.5), title='Важность признаков (доля суммарного выигрыша по всем 12 моделям)')
plt.tight_layout(); plt.show()
""")
md("""
**Gain** — насколько в сумме уменьшилась ошибка от разбиений по этому признаку. Подсказки по названиям:
- `cos_*`, `ent_*` — сходство спектров с библиотекой; `an_*` — аналоги;
- `fp_*` — FPNet (предсказанный по спектру фингерпринт против фингерпринта кандидата);
- `frag_*` — фрагментация in silico; `co_*` — приоры COCONUT; `pp_*` — популярность / патенты / LOTUS / NPAtlas;
- суффиксы `_rank`, `_gap`, `_z`, `_frank` — тот же признак относительно других кандидатов (место в запросе, отставание от лучшего, внутри формулы).
""")

md("""
### Почему кандидат оказался наверху: разложение скора по признакам

LightGBM умеет раскладывать скор каждого кандидата на **вклады признаков** (SHAP-значения, `pred_contrib=True`):
скор = базовое значение + сумма вкладов. Положительный вклад поднимает кандидата, отрицательный опускает.
Сравним правильный ответ и самого сильного неправильного конкурента.
""")
code("""
contrib = np.mean([m.predict(X, pred_contrib=True) for m in models], axis=0)   # [кандидаты, признаки + базовое]
score = contrib.sum(1)
rival = int(np.argmax(np.where(g.label.to_numpy() == 1, -np.inf, score)))
c = pd.DataFrame({'правильный': contrib[true_i, :-1], 'конкурент': contrib[rival, :-1]}, index=feats)
c['разница'] = c['правильный'] - c['конкурент']
print('место правильного в ансамбле:', int((score > score[true_i]).sum()) + 1, '| скор правильного',
      round(score[true_i], 3), '| скор конкурента', round(score[rival], 3))
print('правильный:', g.cand_smiles[true_i][:80]); print('конкурент:', g.cand_smiles[rival][:80])
c.reindex(c['разница'].abs().sort_values(ascending=False).index).head(10).round(3)
""")
md("""
В таблице — признаки, которые сильнее всего различили этих двух кандидатов. Так можно разбирать ошибки модели:
если правильный проигрывает, видно, на каком признаке.
""")

md("""
## 7. Ансамбль: зачем 12 моделей

A4Q — это 12 моделей: 4 фолда × 3 seed. Каждая обучена на своей части данных (фолды) и со своей случайностью (seed:
какие признаки и строки видит каждое дерево). Скор — среднее. Модели ошибаются по-разному, и при усреднении
случайные ошибки гасятся.
""")
code("""
def mrr(score, d):
    rr = []
    for _, gi in d.assign(_s=score).groupby('molecule_id'):
        pos = gi.label.to_numpy() == 1
        if not pos.any():
            rr.append(0.0); continue
        r = int((gi._s.to_numpy() > gi._s.to_numpy()[pos].max()).sum()) + 1
        rr.append(1 / r if r <= 25 else 0.0)
    return float(np.mean(rr))

Xall = df[feats]
single = [mrr(m.predict(Xall), df) for m in models]
ens = mrr(np.mean([m.predict(Xall) for m in models], axis=0), df)
print('MRR@25 одиночных моделей:', ' '.join(f'{v:.3f}' for v in single))
print(f'среднее одиночных {np.mean(single):.3f} | ансамбль из 12 {ens:.3f}')
""")
md("""
Ансамбль обычно не хуже лучшей одиночной модели и стабильнее: не зависит от удачи одного seed.

## Итог

- **Дерево решений** — серия вопросов «признак ≤ порог?» с числом в листе.
- **Бустинг** — сотни маленьких деревьев, каждое учится на ошибках (градиентах) суммы предыдущих, с маленьким шагом.
- **Ранняя остановка** решает, сколько деревьев брать, чтобы не переобучиться.
- **Lambdarank** — то же самое, но градиенты считаются из того, как перестановки меняют метрику ранжирования.
- **Наш A4Q** — 12 таких моделей по 136 признакам; скор кандидата = среднее сумм деревьев; разложение по признакам объясняет любое решение.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, "notebooks/learn/gradient_boosting_explained.ipynb")
print("ok", len(cells), "cells")
