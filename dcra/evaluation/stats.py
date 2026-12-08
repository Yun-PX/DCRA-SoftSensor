"""Friedman and Nemenyi ranks, paired Wilcoxon, and tail summaries."""
import hashlib
from pathlib import Path
import json
import numpy as np
from scipy import stats
from dcra.evaluation.results import BLOCKS, FINAL, FROZEN, GROUPS, METHODS, TASKS
from dcra.paths import RESULTS

OUT = RESULTS / 'paper_assets/data'


def sota_fingerprint(table):
    """Fingerprint the matched GRU scores used by the statistical analysis."""
    items = [(key, [table[key][metric] for metric in
                    ("rmse", "worst_10pct_rmse", "ntr", "post_switch_rmse")])
             for key in sorted(table)]
    return hashlib.sha256(json.dumps(items, allow_nan=False).encode("utf-8")).hexdigest()

def write_json(path, data):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def signed_rank(delta):
    # Double midranks to enumerate the exact distribution with integer indices.
    kept = delta[delta != 0]
    if not len(kept):
        return {"statistic": 0., "p_value": 1., "nonzero_pairs": 0}
    weights = (2 * stats.rankdata(np.abs(kept), method="average")).astype(int)
    total = int(weights.sum())
    positive = int(weights[kept > 0].sum())
    counts = np.zeros(total + 1, dtype=np.int64)
    counts[0] = 1
    for w in weights:
        counts[w:] += counts[:-w].copy()
    extreme = min(positive, total - positive)
    p = min(1., 2 * counts[:extreme + 1].sum() / (2 ** len(kept)))
    return {"statistic": extreme / 2, "p_value": float(p), "nonzero_pairs": len(kept)}


def statistical_tests(table, digest, quantiles=None, replay_audit=None):
    # Per-block ranks are unchanged by division by the positive frozen RMSE.
    # Use frozen RMSE ratios for Wilcoxon so different task units do not set rank order.
    raw = np.array([[table[task, tau, m]["rmse"] for m in METHODS] for task, tau in BLOCKS])
    normalized = raw / raw[:, [METHODS.index(FROZEN)]]
    rank = stats.rankdata(raw, method="average", axis=1)
    n, k = rank.shape
    friedman = stats.friedmanchisquare(*raw.T)
    averages = rank.mean(0)
    sem = np.sqrt(k * (k + 1) / (6 * n))
    # Demšar (2006), Eq. 8. The studentized-range quantile is divided by sqrt(2).
    critical = {str(a): float(stats.studentized_range.ppf(1 - a, k, np.inf) * sem / np.sqrt(2))
                for a in (.05, .01)}
    differences = np.abs(averages[:, None] - averages)
    pairs = stats.studentized_range.sf(differences * np.sqrt(2) / sem, k, np.inf)
    control = METHODS.index(FINAL)
    wilcoxon = {}
    for j, method in enumerate(METHODS):
        if method == FINAL:
            continue
        wilcoxon[method] = {**signed_rank(normalized[:, control] - normalized[:, j]),
                            "raw_rmse": signed_rank(raw[:, control] - raw[:, j]),
                            "comparator_role": "within-family control" if method in GROUPS["Ours"] else "external"}
    order = sorted(zip(METHODS, averages.tolist()), key=lambda pair: (pair[1], pair[0]))
    result = {"sota_metrics_sha256": digest, "locked_method": FINAL, "blocks": BLOCKS, "methods": METHODS,
              "block_count": n, "method_count": k, "metric": "test RMSE", "average_rank": dict(order),
              "friedman": {"chi2": float(friedman.statistic), "df": k - 1, "p_value": float(friedman.pvalue)},
              "nemenyi": {"critical_difference": critical, "pairwise_p_values": {
                  a: {b: float(pairs[i, j]) for j, b in enumerate(METHODS)} for i, a in enumerate(METHODS)},
                  "reference": "https://jmlr.org/papers/v7/demsar06a.html"},
              "wilcoxon": {"control": FINAL, "alternative": "two-sided", "multiplicity_adjustment": "none",
                           "differences": "DCRA minus comparator, both divided by matched Frozen_GRU RMSE",
                           "zero_method": "discard zero differences", "p_value_method": "exact sign randomization with midranks",
                           "comparisons": wilcoxon},
              "interpretation": "Multiple delays reuse the same task streams, so block-level p-values are descriptive.",
              "tail_absolute_error_quantiles": quantiles, "replay_audit": replay_audit}
    write_json(OUT / "statistical_tests_and_errors.json", result)
    print(f"Friedman chi2={friedman.statistic:.9f}, p={friedman.pvalue:.9g}. Nemenyi CD={critical}", flush=True)
    return result
