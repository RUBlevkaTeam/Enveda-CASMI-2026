"""A0 трека A (класс 3): гейт и цена вставки по выходам симуляции E1 и OOF E1-lite — обёртка над casmi.gen3.a0 (аргументы — как у модуля; docs/class3-plan.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.gen3.a0 import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
