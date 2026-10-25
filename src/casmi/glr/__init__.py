"""Свой раннер GLACIER для ноутбука сабмита (замена обёртки casmi26-glacier: gl_runner.py, gl_fuse.py, shim/).

Чистая комната: поведение воспроизводится по спецификации docs/glr-spec.md (контракт in/out.json, скор gl_ex_mean,
слияние с ранжированием), а не по коду обёртки. Числовые ядра (kernels.py) — из casmi.e1 (MIT, ahmedberatozer).
Фасад ноутбука — файл gl_runner.py; совместимый с gl_fuse модуль даёт run_gl и rerank_multi.
"""
