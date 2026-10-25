"""ТОЛЬКО ДЛЯ ТЕСТОВ: плейсхолдер пакета einops (не настоящий einops и не его код).

Вендор ms-pred импортирует einops на уровне модуля (ms_pred/nn_utils/nn_utils.py: rearrange, repeat, pack, unpack,
einops.layers.torch.Rearrange), а путь ICEBERG эти функции не вызывает. Локально einops не установлен, поэтому тесты
icr, которым нужен импорт вендора, кладут этот каталог (tests/fixtures/icr_einops) в PYTHONPATH подпроцесса. Код
раннера einops не подменяет: на Kaggle стоит настоящее колесо einops 0.8.2. Любой вызов — RuntimeError.
"""
__version__ = '0.0.0+icr-test-placeholder'


def _unavailable(name):
    def fn(*args, **kwargs):
        raise RuntimeError(f'einops.{name}: тестовый плейсхолдер tests/fixtures/icr_einops, вызов не поддерживается')
    fn.__name__ = fn.__qualname__ = name
    return fn


rearrange = _unavailable('rearrange')
repeat = _unavailable('repeat')
pack = _unavailable('pack')
unpack = _unavailable('unpack')
