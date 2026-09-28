"""Пути к данным и параметры пайплайна."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_data_dir() -> Path:
    """Папка с train.parquet: $CASMI_DATA, затем ./data, затем /kaggle/input/**."""
    env = os.environ.get("CASMI_DATA")
    if env:
        return Path(env)
    local = PROJECT_ROOT / "data"
    if (local / "train.parquet").exists():
        return local
    hits = glob.glob("/kaggle/input/**/train.parquet", recursive=True)
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("train.parquet не найден: задай CASMI_DATA или подключи данные соревнования")


def artifacts_dir() -> Path:
    """Кэши и артефакты: $CASMI_ARTIFACTS или ./artifacts."""
    path = Path(os.environ.get("CASMI_ARTIFACTS", PROJECT_ROOT / "artifacts"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class BaselineParams:
    """Параметры бейзлайна; значения по умолчанию совпадают с исходным ноутбуком."""

    ppm: float = 10.0            # стартовое окно по массе
    max_ppm: float = 200.0       # окно удваивается, пока кандидатов < top_k и ppm <= max_ppm
    bin_width: float = 0.01      # ширина бина m/z, Да
    top_peaks: int = 60          # сколько самых интенсивных пиков оставлять
    precursor_margin: float = 0.5  # пики с m/z >= pmz - margin выбрасываются
    top_k: int = 25
    ppm_penalty: float = 0.001   # score = sim - ppm_penalty * ppm_err (масса — тай-брейкер)
    # Отклонения от бейзлайна (значения по умолчанию = поведение исходного ноутбука)
    adducts: str = "table"       # 'table' — таблица ноутбука; 'parsed' — разбор любой записи аддукта
    pool_key: str = "inchikey14"  # 'inchikey14' — колонка данных; 'metric_key' — ключ метрики (дедуп таутомеров)
    pool_mass: str = "observed"  # 'observed' — медиана нейтральных масс строк; 'formula' — по molecular_formula
    # Порядок пула при равных массах (у изомеров с массой по формуле она совпадает точно, и при равных
    # скорах именно он решает ранг): 'numpy' — как в ноутбуке (np.argsort, зависит от порядка вставки
    # и версии numpy); 'hash' — по crc32 ключа: детерминированно и не зависит от источника/режима.
    tie_order: str = "numpy"

    @property
    def adduct_table(self):
        """Аргумент table для casmi.adducts.neutral_mass(es)."""
        from casmi.adducts import BASELINE_ADDUCTS
        return {"table": BASELINE_ADDUCTS, "parsed": None}[self.adducts]
