"""Run trajectory hedge calibration, causal replay, and report generation."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import save_json, write_csv
from dcra.reproduction.prepare_gate import TASKS, schedule
from dcra.reproduction.hedge_worker import REFERENCES, RESULTS, read_settings


METHODS = (*REFERENCES, "TrajHedge_MS")


def aggregate():
    settings = {k: read_settings(k) for k in TASKS}
    rows, switches = [], []
    for key, setup in settings.items():
        for tau in setup["delays"]:
            result = json.loads((RESULTS / f"evaluated_{key}_{tau}.json").read_text(encoding="utf-8"))
            rows.extend(row for row in result["metrics"] if row["method"] in METHODS)
            if result["switch_stats"] is not None:
                switches.append(result["switch_stats"])
    keys = {(row["task"], row["tau"], row["method"]) for row in rows}
    if len(keys) != len(rows) or len(keys) != 24 * len(METHODS):
        raise RuntimeError("Incomplete architecture hedge diagnostics")
    write_csv(RESULTS / "trajectory_hedge_summary.csv", rows)
    save_json(RESULTS / "trajectory_hedge_summary.json",
              {"metrics": rows, "settings": settings, "tep34_switches": switches})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    worker = ROOT / "dcra/reproduction/hedge_worker.py"
    schedule([(["calibrate", key], f"calibrated_{key}") for key in TASKS if not (RESULTS / f"calibrated_{key}.json").exists()],
             args.gpu_ids, worker, output_dir=RESULTS)
    heavy_first = ("tep_selected", "gas_nox", "gas_co", "tep_e", "mining")
    schedule([(["evaluate", key, str(tau)], f"evaluated_{key}_{tau}")
              for key in heavy_first for tau in reversed(read_settings(key)["delays"])
              if not (RESULTS / f"evaluated_{key}_{tau}.json").exists()], args.gpu_ids, worker, output_dir=RESULTS)
    aggregate()


if __name__ == "__main__":
    main()
