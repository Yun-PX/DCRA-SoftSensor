"""Reproduce backbone training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dcra.reproduction.run import main


if __name__ == "__main__":
    main("backbone training")

