"""Result parsing and task-balanced normalization."""
from collections import defaultdict
import csv
import json
from math import isfinite
from statistics import mean
from dcra.paths import RESULTS

FINAL = "DCRA"
FROZEN = "Frozen_GRU"
TASKS = {
    "gas_nox": ("Gas NOX", (1, 6, 12, 24, 48)),
    "gas_co": ("Gas CO", (1, 6, 12, 24, 48)),
    "mining": ("Mining Flotation", (1, 3, 6, 12)),
    "tep_e": ("TEP XMEAS(38)", (1, 4, 8, 16, 32)),
    "tep_selected": ("TEP XMEAS(34)", (1, 4, 8, 16, 32)),
}
BLOCKS = [(task, tau) for task, (_, delays) in TASKS.items() for tau in delays]
GROUPS = {
    "Static": (FROZEN,),
    "Industrial Adaptive": ("EWMA_Bias", "Delayed_OFT", "Delayed_RLS", "Delayed_JITL"),
    "2024–2026 Delayed OTSF SOTA": ("TAFAS", "Proceed", "SOLID_Tuned", "ADAPT_Z_Online"),
    "Ours": ("DCRA w/o Hazard", "DCRA-Fixed", FINAL),
}
METHODS = tuple(m for group in GROUPS.values() for m in group)
METRICS = ("rmse", "mae", "r2", "worst_10pct_rmse", "ntr", "latency_ms_per_step", "post_switch_rmse")
HEADERS = ("RMSE", "MAE", "R²", "Worst-10%", "NTR (%)", "ms/step", "Post-Switch")


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def load_rows(name):
    numeric = {*METRICS, "tau", "seed", "noise_fraction", "test_rows", "delay_minutes"}
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as handle:
        return [{k: (float(v) if v else None) if k in numeric else v for k, v in row.items()}
                for row in csv.DictReader(handle)]


def row_index(rows, keys):
    indexed = {tuple(row[key] for key in keys): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate rows for {keys}")
    return indexed


def sota_index(rows):
    observed = row_index([r for r in rows if r["experiment"] == "sota"], ("task", "tau", "method"))
    expected = {(task, tau, method) for task, tau in BLOCKS for method in METHODS}
    if observed.keys() != expected:
        raise ValueError(f"Incomplete benchmark SOTA matrix: {expected ^ observed.keys()}")
    if any(not isfinite(observed[key]["rmse"]) or observed[key]["rmse"] <= 0 for key in expected):
        raise ValueError("benchmark contains invalid RMSE")
    return observed


def normalized(table, reference, method, blocks=BLOCKS):
    per_task = defaultdict(list)
    for task, tau in blocks:
        r, f = table[task, tau, method], reference[task, tau, FROZEN]
        post = r.get("post_switch_rmse")
        per_task[task].append((r["rmse"] / f["rmse"], r["worst_10pct_rmse"] / f["worst_10pct_rmse"],
                               r["ntr"], r["latency_ms_per_step"],
                               post / f["post_switch_rmse"] if post is not None else None))
    task_means = {k: [mean(col) if all(x is not None for x in col) else None for col in zip(*v)]
                  for k, v in per_task.items()}
    overall = [mean(x for x in metric if x is not None) if any(x is not None for x in metric) else None
               for metric in zip(*task_means.values())]
    return task_means, overall


def audit_aggregate(table, sota, official):
    metrics = ("rmse_over_frozen", "worst_over_frozen", "ntr", "ms_per_step", "tep_post_over_frozen")
    checked = 0
    for row in official:
        method = row["method"]
        _, actual = normalized(table, sota, method)
        for metric, value in zip(metrics, actual):
            if row[metric] != value:
                raise ValueError(f"Locked aggregate mismatch for {method} {metric}: {value} != {row[metric]}")
            checked += 1
        outcomes = [outcome(table, sota, key, method) for key in BLOCKS]
        for label, sign in (("wins", 1), ("ties", 0), ("losses", -1)):
            if row[f"final_{label}"] != outcomes.count(sign):
                raise ValueError(f"Locked aggregate outcome mismatch for {method} {label}")
            checked += 1
    return checked


def outcome(table, reference, key, method):
    task, tau = key
    gap = table[task, tau, method]["rmse"] - table[task, tau, FINAL]["rmse"]
    tolerance = max(1e-10, 1e-7 * reference[task, tau, FROZEN]["rmse"])
    return 1 if gap > tolerance else (-1 if gap < -tolerance else 0)
