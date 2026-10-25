"""Трек B: дообучение GLACIER на timsTOF (docs/glacier-ft-plan.md).

Модули:
  evaluate — G0 / G5: iso-MRR GLACIER внутри блока формулы ответа по окнам A4R валидации, парные сравнения двух наборов
             скоров GL (официальный против дообученного), страты MSG, чувствительность K0 и ворота go / no-go;
  data     — G2: строки train.parquet → элементы дообучения (CE / аддукт / прибор по правилам раннера GL, пики,
             сдвиг массы электрона ровно один раз), исключения по ключу метрики и формуле, внутренний val, манифест;
  msp      — загрузка вендора ms-pred (MIT, src/casmi/glft/vendor) со своими заменами DGL / torch_scatter /
             pygmtools / pytorch_lightning;
  score    — скоринг GLACIER (gl_ex_mean) и модель для дообучения на чистом ядре casmi.glr (docs/glr-spec.md): вход из
             таблиц запросов, прогон in.json → out.json, CLI для кернелов. Прежние runner.py / spectra.py (производны от
             обёртки casmi26-glacier, n-gram аудит 2026-10-25 FAIL) удалены — EXPERIMENTS §40;
  train    — G1: дообучение (e2e-лосс по пикам, L2-SP, заморозка частей, AMP, резюме, экспорт {hyper_parameters,
             state_dict}).
"""
