"""Закреплённые значения раннера ICEBERG (docs/icr-design.md §1.2, §2.8): sha256 и размеры чекпойнтов gen / inten.

Только литералы, без импортов: модуль читает api.py до загрузки torch, тесты могут подменить пины (--gen-sha /
--inten-sha).
"""

# Пины чекпойнтов ICEBERG (наше расширение, docs/icr-spec.md §3.1): <pkg>/ckpt/gen.pt и <pkg>/ckpt/inten.pt —
# наш экспорт официальных чекпойнтов ms-pred MassSpecGym msg_all (FragGNN и IntenGNN), кернел
# kratosyan/casmi-iceberg-ckpt (scripts/prepare_kaggle_iceckpt.py, EXPERIMENTS §42): тензоры побитно и hyper_parameters
# равны официальным, ключей на '_' нет; с файлами ckpt/*.pt casmi26-iceberg побайтно не совпадают (там лишний ключ
# source, +128 байт).
ICR_GEN_SHA256 = '96aa974b6521e759863e134fa515197788ceed4fdce32c1c6c65f23c4b55c823'
ICR_GEN_BYTES = 14561116
ICR_INTEN_SHA256 = 'a9bd8c8905b2857dd6f64a9918b70698ba36cdc871b4a71f63977869fbdba838'
ICR_INTEN_BYTES = 13792909
