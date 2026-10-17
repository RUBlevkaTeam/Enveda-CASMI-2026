"""Трек B: дообучение GLACIER на timsTOF (docs/glacier-ft-plan.md).

Модули:
  evaluate — G0 / G5: iso-MRR GLACIER внутри блока формулы ответа по окнам A4R валидации, парные сравнения двух наборов
             скоров GL (официальный против дообученного), страты MSG, чувствительность K0 и ворота go / no-go;
  data     — G2: строки train.parquet → элементы дообучения (CE / аддукт / прибор по правилам раннера GL, пики,
             сдвиг массы электрона ровно один раз), исключения по ключу метрики и формуле, внутренний val, манифест;
  spectra  — свои спектральные ядра раннера (чистка пиков, энтропийное сходство) — без кода обёрток SIM-4;
  msp      — загрузка вендора ms-pred (MIT, src/casmi/glft/vendor) со своими заменами DGL / torch_scatter /
             pygmtools / pytorch_lightning;
  runner   — свой скорер GLACIER (gl_ex_mean, WP11) на вендоре: замена gl_runner.py с тем же контрактом in/out.json;
  train    — G1: дообучение (e2e-лосс по пикам, L2-SP, заморозка частей, AMP, резюме, экспорт {hyper_parameters,
             state_dict}).
"""
