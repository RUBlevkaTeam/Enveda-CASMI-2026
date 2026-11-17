# Вопрос хосту про атлас ICEBERG (черновик, 17.11.2026)

> **17.11, поправка: вопрос хосту не нужен, не отправлять.** Хост уже ответил в теме 745134: выходы атласа ICEBERG использовать можно
> (публичные выходы модели, не веса), в том числе как библиотеку в приватном датасете вместе с кодом получения
> (docs/discussions-2026-10-15.md:26, docs/month-plan-2026-10-31.md:9 и :121). Черновик ниже составлен без сверки с этими записями — оставлен
> для истории. Открытым остаётся только разрешение авторов атласа на публичную выкладку подмножества (письмо отправлено 17.11).


Публикует пользователь на форуме соревнования (у сессии нет браузера с входом). Прежние ответы хоста, на которые опираемся:
745134 — выходы моделей разрешены; 750330 (17.10) — NIST и всё производное, включая веса, запрещено.

**Что нужно понять до публикации входов (25–30.11):**
1. Считается ли атлас допустимым внешним источником: предсказания открытые, но чем обучена модель атласа, на сайте не сказано, а
   структуры NIST'23 из открытой части убраны «to avoid license conflict». Если модель атласа обучена на NIST'23, это «производное
   от NIST» по посту 750330 или «выход модели» по посту 745134?
2. Достаточно ли сослаться на открытый сайт, или наше подмножество спектров обязано лежать публичным датасетом Kaggle (на сайте
   лицензии нет, разрешение авторов запрошено письмом).

**Цена вопроса:** пост публичный — соперники узнают, что атлас даёт прирост. Варианты: (а) спросить сейчас и открыто; (б) дождаться
ответа авторов атласа про обучающие данные и лицензию и спрашивать хоста уже с фактами; (в) спросить в общем виде, не называя атлас.
Рекомендация: (в) сейчас — ответ нужен до того, как на слой будет завязан финал; название источника раскрыть при публикации входов.

---

## Вариант (в): общий вопрос, без названия источника

**Title:** Predicted-spectra databases as external data: two clarifications

Hi @host,

Two clarifications about external data, following your earlier answers that model outputs are allowed and that NIST and anything
derived from it (including weights) is not.

1. A public, free web resource offers MS/MS spectra *predicted* by a published model for PubChem structures. The resource does
   not serve predictions for the structures that are in NIST and does not include any NIST spectra. If the model behind it was
   trained on data that includes NIST, are its predictions for non-NIST structures acceptable as external data ("model
   outputs"), or do they count as "derived from NIST"?

2. If such predictions are acceptable: the resource is public but has no explicit licence for redistribution. Is it enough to
   name the source and the exact list of structures we fetched in the solution write-up, or must the subset we use be uploaded
   as a public Kaggle dataset before the deadline?

Thanks!

---

## Вариант (а): то же с названием источника

**Title:** ICEBERG PubChem atlas (iceberg-ms.mit.edu) as external data

Hi @host,

The Coley group hosts a public atlas of ICEBERG-predicted MS/MS spectra for ~91M PubChem structures
(https://iceberg-ms.mit.edu/, Wang et al., bioRxiv 2025). Its public part excludes all NIST'23 structures "to avoid license
conflict"; the site does not say what the model was trained on.

1. Are these predicted spectra for non-NIST structures acceptable external data (model outputs), given your earlier ruling that
   NIST and anything derived from it, including weights, is not allowed?
2. The atlas is public but has no stated licence. Is naming the source and the list of structures enough, or must the subset we
   use be shared as a public Kaggle dataset before the deadline? (We have asked the authors for permission to redistribute.)

Thanks!
