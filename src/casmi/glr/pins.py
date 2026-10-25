"""Закреплённые значения раннера GLACIER (docs/glr-spec.md §2.1, §7): вариант LinSAT по умолчанию и пин чекпойнта.

Только литералы, без импортов: модуль читают и linsat.py (torch), и api.py без torch — фасад gl_runner.py в процессе
ноутбука отдаёт DEFAULT_LINSAT, не загружая torch (§1.9).
"""

# Вариант LinSAT по умолчанию (§7): заглушка до спайка на GPU — там выбирается вариант с точным равенством gl_out.json
# на всех эталонах.
# Переменной окружения нет; переопределение — только --linsat / load_model(..., linsat=...).
DEFAULT_LINSAT = "paper"

# Пин чекпойнта GLACIER (наше расширение, §3.6 п.2): <pkg>/ckpt/glacier.pt — наш экспорт официального ms-pred
# GLACIER_checkpoint/best.ckpt (sha256 5a47cecc…), кернел kratosyan/casmi-glacier-ckpt (scripts/prepare_kaggle_glckpt.py):
# те же 264 тензора побитно и те же hyper_parameters, что у ckpt/glacier.pt ahmedberatozer/casmi26-glacier (9192e4c2…,
# 60 531 887 байт — там лишний ключ source); раннер читает только hyper_parameters и state_dict.
GLR_CKPT_SHA256 = "83356654a3018da8e5b000d88dc15fefb46dd71e49bf27bc705e2508e7311c1a"
GLR_CKPT_BYTES = 60_531_695
