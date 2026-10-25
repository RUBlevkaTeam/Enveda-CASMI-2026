"""ТОЛЬКО ДЛЯ ТЕСТОВ: плейсхолдер einops.layers.torch (см. tests/fixtures/icr_einops/einops/__init__.py)."""


class Rearrange:
    """Создание экземпляра — RuntimeError: путь ICEBERG этот слой не строит."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError('einops.layers.torch.Rearrange: тестовый плейсхолдер tests/fixtures/icr_einops, '
                           'вызов не поддерживается')
