"""Этап P трека A (класс 3): запросы clean/control/domain для FRIGID и оценки — обёртка над casmi.gen3.prep (аргументы — как у модуля; docs/class3-plan.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.gen3.prep import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
