# Вопрос хосту про v4b-артефакты ahmed: черновик (04.11)

Опубликовано пользователем 05.11 (ответом на комментарий Marie Killian 3545819 в 748882, если не сказано иное). Ответа пока нет. Куда: тред 748882 (там же ответ Q2 от 27.10) или 753662; новой темы лучше не открывать. Без имён нашего кода и кернелов.

## Текст (английский, для форума)

> Question about the v4b artifacts from `ahmedberatozer/casmi26-training-code` (MIT) and the weights trained with it.
>
> The training scripts for the Engine-1 stack are public: the DreaMS fine-tune (`fe_D`), the LightGBM LambdaRank ranker (`ranker_v4b`), the fragnet stages and the prior tables. The weights were produced earlier. After the fits, some of the scripts were edited (a helper that re-wraps an EMA checkpoint was written afterwards; the training log of the ranker is not published; some scripts were changed after the runs). The training data are only train.parquet, the public pool and public libraries, and the DreaMS starting checkpoint is the official one.
>
> You wrote on 27.10 that published author code is enough even if nobody reruns it (answer to Q2 in 748882). Does this also cover weights whose code was edited after the run, so that the published code is no longer byte-identical to what produced the weights? If a team retrains those components itself from the published code and gets slightly different weights, is that the preferred route, or is using the author's original weights also fine?
>
> A second question that is open in 753502 and 748065: if a team has two final submissions and only one of them meets the reproducibility requirement, does the team still count for prizes and medals?

## Что знаем (для нас, не для поста)

- Наш финал A (c19, теперь A0) грузит `fe_D.pt` (sha 8ae5bee2…) и `ranker_v4b.pkl` (6172e926…) ahmed. Финал B (c21, теперь B0) обучает обе вещи заново из его кода на разрешённых данных (c12-R).
- compliance-2026-10-23.md: fe_D — «условно» (EMA перезавёрнут вручную, скрипт извлечения написан задним числом); ranker_v4b — «условно» (лога нет, скрипты правились после прогонов, выборка запросов воспроизводится, 15 701).
- Ответ 27.10 (3545813 / Q2): код, опубликованный автором, достаточен даже без перезапуска. 30.10 хост назвал готовые датасеты внешними данными (расходится с 27.10, спрашивают другие в 753662).
- Не писать в пост: что c19 грузит эти файлы, названия наших кернелов, счета.
