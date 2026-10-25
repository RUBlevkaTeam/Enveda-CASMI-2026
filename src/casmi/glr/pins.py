"""Закреплённые значения раннера GLACIER (docs/glr-spec.md §2.1, §7): вариант LinSAT по умолчанию и пин чекпойнта.

Только литералы, без импортов: модуль читают и linsat.py (torch), и api.py без torch — фасад gl_runner.py в процессе
ноутбука отдаёт DEFAULT_LINSAT, не загружая torch (§1.9).
"""

# Вариант LinSAT по умолчанию (§7): заглушка до спайка на GPU — там выбирается вариант с точным равенством gl_out.json
# на всех эталонах.
# Переменной окружения нет; переопределение — только --linsat / load_model(..., linsat=...).
DEFAULT_LINSAT = "paper"

# Пин чекпойнта GLACIER (наше расширение, §3.6 п.2): <pkg>/ckpt/glacier.pt пакета casmi26-glacier.
GLR_CKPT_SHA256 = "9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12"
GLR_CKPT_BYTES = 60_531_887
