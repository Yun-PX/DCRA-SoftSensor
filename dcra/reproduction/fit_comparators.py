"""Run the comparator fits study, resuming atomic task and delay artifacts."""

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


RESULTS = OUTPUT_ROOT / "comparator_fits"
VERSION = 1
TITLES = dict(zip(TASKS, ("Gas NOX", "Gas CO", "Mining Flotation", "TEP XMEAS(38)", "TEP XMEAS(34)")))
MAIN = ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_JITL", "TAFAS",
        "Proceed", "Delayed_RLS", "DCRA-6B")
ABLATIONS = ("DCRA-6B", "DCRA-6B w/o Anchor")
SOURCES = {
    "Delayed_JITL": "https://www.sciencedirect.com/science/article/pii/S0169743910001759",
    "SOLID": "https://arxiv.org/abs/2310.14838",
    "TAFAS": "https://arxiv.org/abs/2501.04970",
    "Proceed": "https://arxiv.org/abs/2412.08435",
    "ADAPT_Z": "https://openreview.net/pdf?id=s4U2FWEMTU",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reusable(name):
    path = RESULTS / f"{name}.json"
    return path.is_file() and read_json(path).get("version") == VERSION


def leaderboard(index, settings, methods):
    report = []
    for method in methods:
        fields = {k: [] for k in ("rmse_over_frozen", "worst_over_frozen", "ntr", "latency_ms_per_step")}
        posts = []
        wins, ties, losses = 0, 0, 0
        for key, setup in settings.items():
            task = {k: [] for k in fields}
            post = []
            for tau in setup["delays"]:
                row, frozen, bh = (index[key, tau, m] for m in (method, "Frozen_GRU", "DCRA-6B"))
                task["rmse_over_frozen"].append(row["rmse"] / frozen["rmse"])
                task["worst_over_frozen"].append(row["worst_10pct_rmse"] / frozen["worst_10pct_rmse"])
                task["ntr"].append(row["ntr"])
                task["latency_ms_per_step"].append(row["latency_ms_per_step"])
                if key.startswith("tep"):
                    post.append(row["post_switch_rmse"] / frozen["post_switch_rmse"])
                delta = row["rmse"] - bh["rmse"]
                tolerance = max(1e-10, 1e-7 * frozen["rmse"])
                wins += delta > tolerance
                ties += abs(delta) <= tolerance
                losses += delta < -tolerance
            for field in fields:
                fields[field].append(mean(task[field]))
            if post:
                posts.append(mean(post))
        report.append({"method": method, **{k: mean(v) for k, v in fields.items()}, "tep_post_over_frozen": mean(posts),
                       "bh_wins": wins, "bh_ties": ties, "bh_losses": losses})
    return report


def summary_table(rows):
    lines = ["| Method | RMSE / Frozen | Worst-10% / Frozen | NTR | TEP Post-Switch / Frozen | ms/step | BH wins / ties / losses |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        wins = f"{r['bh_wins']} / {r['bh_ties']} / {r['bh_losses']}" if r["method"] != "DCRA-6B" else "—"
        lines.append(f"| {r['method']} | {r['rmse_over_frozen']:.2%} | {r['worst_over_frozen']:.2%} | "
                     f"{r['ntr']:.2%} | {r['tep_post_over_frozen']:.2%} | {r['latency_ms_per_step']:.3f} | {wins} |")
    return lines






def aggregate():
    settings = {key: read_json(RESULTS / f"calibrated_{key}.json") for key in TASKS}
    rows, switches, audits = [], [], {}
    expected = set()
    for key, setup in settings.items():
        for tau in setup["delays"]:
            r = read_json(RESULTS / f"evaluated_{key}_{tau}.json")
            rows.extend(row for row in r["metrics"] if row["method"] in (*MAIN, *ABLATIONS))
            expected.update((key, tau, method) for method in (*MAIN, *ABLATIONS))
            audits[f"{key}/{tau}"] = {m: score for m, score in
                                      r["standalone_prediction_rms_scaled"].items() if m in (*MAIN, *ABLATIONS)}
            if r["tep34_switches"] is not None:
                switches.append(r["tep34_switches"])
    index = {(r["task"], r["tau"], r["method"]): r for r in rows}
    if len(rows) != len(index) or set(index) != expected or len(rows) != 24 * len(set((*MAIN, *ABLATIONS))) or len(switches) != 5:
        raise RuntimeError("Incomplete comparator fits method, delay, or transition coverage")
    overall = sorted(leaderboard(index, settings, MAIN), key=lambda row: row["rmse_over_frozen"])
    ablations = leaderboard(index, settings, ABLATIONS)
    historical = read_json(OUTPUT_ROOT / "trajectory_hedge/trajectory_hedge_summary.json")["metrics"]
    for r in historical:
        key = (r["task"], r["tau"], r["method"])
        if r["method"] in ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_RLS") and index[key] != r:
            raise RuntimeError(f"Unexpected historical baseline change for {key}")
    write_csv(RESULTS / "comparator_fits_summary.csv", rows)
    save_json(RESULTS / "comparator_fits_summary.json", {
        "metrics": rows, "settings": settings, "leaderboard": overall, "ablations": ablations,
        "tep34_switches": switches, "standalone_prediction_rms_scaled": audits, "sources": SOURCES,
        "protocol": {
            "release": "Labels strictly overdue from missing hours can arrive before prediction. Same-clock arrivals are released after scoring.",
            "normalization": "Normalize by matched Frozen GRU, average by delay within task, then weight tasks equally.",
            "tie_tolerance": "max(1e-10, 1e-7 times the matching Frozen RMSE)",
            "moment_seeding": "Lower trajectory half of the early pre-test validation prefix, per delay. Score hazard grid only on the subsequent suffix.",
            "offline_folds": "Reuse residual folds chronological fold caches; Fold 2 was the existing backbone's validation segment. "
                             "Adapter weights train only on Fold 1; Fold 2 selects checkpoints.",
            "latency": "Independent single-method scaled predict/score/release replay of the first 1536 steps, with a CUDA Graph backbone. "
                       "Four historical timings are reused as stored and use prior-stage protocols.",
        },
    })
    print(f"comparator fits complete: {len(rows)} rows, {len(overall)} leaderboard methods and {len(switches)} TEP-34 transition reports.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        worker = ROOT / "dcra/reproduction/comparator_worker.py"
        order = ("tep_selected", "tep_e", "gas_nox", "gas_co", "mining")
        jobs = [(["calibrate", key], f"calibrated_{key}") for key in order
                if not reusable(f"calibrated_{key}") or not all(((CHECKPOINTS / "comparator_fits") / f"{m}_{key}.pt").is_file()
                                                               for m in ("Proceed", "ADAPT_Z"))]
        schedule(jobs, args.gpu_ids, worker, output_dir=RESULTS)
        schedule([(["evaluate", key, str(tau)], f"evaluated_{key}_{tau}") for key in order
                  for tau in reversed(read_json(RESULTS / f"calibrated_{key}.json")["delays"])
                  if not reusable(f"evaluated_{key}_{tau}")], args.gpu_ids, worker, output_dir=RESULTS)
    aggregate()


if __name__ == "__main__":
    main()
