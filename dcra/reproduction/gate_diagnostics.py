"""Train and evaluate TrajGate-MS and its ablations across four GPUs."""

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
from dcra.reproduction.prepare_gate import RESULTS, TASKS, schedule
from dcra.reproduction.gate_worker import REFERENCES, STATIC_METHODS, checkpoint, prepared


ABLATIONS = ("TrajGate_MS", *STATIC_METHODS)
MAIN = (*REFERENCES, "Static_PerTau", "TrajGate_MS")
COLORS = ("#a0a9af", "#347f80", "#638a55", "#cc643f", "#66508e")
LABELS = ("Null", "Local EWMA", "Anchor", "Fast RLS", "Slow RLS")
BASES = ("null", "loc", "anchor", "fast", "slow")
TITLES = {"gas_nox": "Gas Turbine NOX", "gas_co": "Gas Turbine CO", "mining": "Mining Flotation",
          "tep_e": "TEP XMEAS(38)", "tep_selected": "TEP XMEAS(34)"}


def equal_weight(index, setups):
    summary = []
    for method in ABLATIONS:
        task_means = []
        wins = 0
        for task, setup in setups.items():
            values = []
            for tau in setup["delays"]:
                r = index[task, tau, method]
                b = index[task, tau, "Frozen_GRU"]
                wins += r["rmse"] < index[task, tau, "Static_PerTau"]["rmse"]
                values.append((r["rmse"] / b["rmse"], r["worst_10pct_rmse"] / b["worst_10pct_rmse"],
                               r["ntr"], r["latency_ms_per_step"]))
            task_means.append(tuple(mean(column) for column in zip(*values)))
        metrics = dict(zip(("rmse_over_frozen", "worst_over_frozen", "ntr", "latency_ms_per_step"),
                           (mean(column) for column in zip(*task_means))))
        summary.append({"method": method, **metrics, "rmse_wins_vs_static_per_tau": wins})
    return summary


def markdown(index, setups, ablations):
    lines = ["# trajectory gate · TrajGate-MS", "", "Cells show RMSE / Worst-10% RMSE / NTR / ms per step. "
             "TEP appends Post-Switch RMSE. NTR is relative to Frozen GRU.", ""]
    for task, setup in setups.items():
        delays = setup["delays"]
        lines.extend([f"## {TITLES[task]}", "", "| Method | " + " | ".join(f"τ={t}" for t in delays) + " |",
                      "|---|" + "---|" * len(delays)])
        for method in MAIN:
            cells = []
            precision = 5 if task.startswith("tep") else 3
            for tau in delays:
                r = index[task, tau, method]
                cell = [f"{r[key]:.{precision}f}" for key in ("rmse", "worst_10pct_rmse")]
                cell.extend((f"{r['ntr']:.1%}", f"{r['latency_ms_per_step']:.3f}"))
                if task.startswith("tep"):
                    cell.append(f"{r['post_switch_rmse']:.5f}")
                cells.append(" / ".join(cell))
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## Equal-weight ablations", "", "Errors are percentages of each task/delay's Frozen GRU metric. "
                  "We average delays inside each task and then weight the five tasks equally.", "",
                  "| Method | RMSE / Frozen | Worst-10% / Frozen | NTR | ms per step | RMSE wins vs Static_PerTau |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in ablations:
        lines.append(f"| {r['method']} | {r['rmse_over_frozen']:.2%} | {r['worst_over_frozen']:.2%} | "
                     f"{r['ntr']:.2%} | {r['latency_ms_per_step']:.3f} | {r['rmse_wins_vs_static_per_tau']}/24 |")
    (RESULTS / "trajectory_gate_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")




def aggregate():
    setups = {key: prepared(key) for key in TASKS}
    rows, latency = [], {}
    for key, setup in setups.items():
        for tau in setup["delays"]:
            job = json.loads((RESULTS / f"evaluated_{key}_{tau}.json").read_text(encoding="utf-8"))
            rows.extend(row for row in job["metrics"] if row["method"] in MAIN)
            latency[f"{key}_{tau}"] = job["shared_component_ms"]
    index = {(r["task"], r["tau"], r["method"]): r for r in rows}
    if len(index) != 24 * len(MAIN) or len(rows) != len(index):
        raise RuntimeError(f"Expected 288 unique rows, got {len(index)}")
    ablations = equal_weight(index, setups)
    case = json.loads((RESULTS / "tep34_switch_gate_case.json").read_text(encoding="utf-8"))
    write_csv(RESULTS / "trajectory_gate_summary.csv", rows)
    save_json(RESULTS / "trajectory_gate_summary.json", {"metrics": rows, "setup": setups, "equal_weight_ablations": ablations,
              "latency_components_ms": latency, "switch_case": case})
    markdown(index, setups, ablations)
    print(f"trajectory gate complete: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    script = ROOT / "dcra/reproduction/gate_worker.py"
    schedule([(["--worker", key], f"prepare_{key}") for key in TASKS if not (RESULTS / f"prepared_{key}.json").exists()],
             args.gpu_ids, ROOT / "dcra/reproduction/prepare_gate.py")
    dynamic = [method for method in ABLATIONS if method not in STATIC_METHODS]
    heavy_first = ("tep_selected", "gas_nox", "gas_co", "tep_e", "mining")
    schedule([(["fit", key, method], f"fit_{key}_{method}") for key in heavy_first for method in dynamic
              if not checkpoint(key, method).exists()], args.gpu_ids, script)
    schedule([(["evaluate", key, str(tau)], f"evaluated_{key}_{tau}") for key in heavy_first for tau in reversed(prepared(key)["delays"])
              if not (RESULTS / f"evaluated_{key}_{tau}.json").exists()], args.gpu_ids, script)
    aggregate()


if __name__ == "__main__":
    main()
