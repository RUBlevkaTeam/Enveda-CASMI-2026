"""Свой раннер ICEBERG для ноутбука сабмита (замена обёртки casmi26-iceberg: ice_runner.py, fuse.py, shim/), MIT.

Чистая комната: поведение воспроизводится по спецификации docs/icr-spec.md (контракт ice_in/ice_out.json, окружение,
пакетное предсказание, замены DGL / torch_scatter, модуль fuse ноутбука), а не по коду обёртки; раскладка и решения —
docs/icr-design.md. Неизменённые модули glr подключены симлинками (_glr/), вендор ms-pred 708148c2 — vendor/.
"""
