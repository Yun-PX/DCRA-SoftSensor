"""Download and validate the public data sources and aligned assay streams."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dcra.data.download import main


if __name__ == "__main__":
    main()

