"""FPNet Engine 1 / PubChem-канала (10 226 бит, архитектура ahmedberatozer) — обучение нашим кодом (WP6).

Модули chem, fpnet, spectra, build, traindata, engine, speclib (library.py), pool, frag, derive, ranker, search
перенесены из пакета `casmi` ahmedberatozer (MIT с 2026-10-13,
датасеты ahmedberatozer/casmi26-v3-models и casmi26-v4b-models, code/casmi/*.py; текст лицензии —
LICENSE-MIT-ahmedberatozer.txt). Архитектура и формат чекпойнта не менялись: веса, обученные здесь
(casmi.e1.train), грузятся `fpnet.ModelBank` из его кода так же, как fpnet_full1.pt.
Свой код: train.py (цикл обучения, подготовка рабочей папки, наши фолды IK14), parity.py (критерий паритета WP6
на псевдотесте), sim.py и rank.py (симуляция строк и обучение своего ранкера Engine 1, WP7); в traindata.py — наши доработки, перечисленные в его шапке.
"""
