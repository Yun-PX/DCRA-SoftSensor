from dcra.paths import RESULTS as OUTPUT_ROOT
"""Assemble benchmark tables, source data, and journal-quality figures."""

import json
from math import isfinite, isclose
from statistics import mean, stdev

from dcra.reproduction.transfer import BACKBONES, ROOT, RESULTS, TASKS as TRANSFER_TASKS, name
from dcra.reproduction.noise import DELAYS, LEVELS, SEEDS
from dcra.reproduction.io import save_json, write_csv
from dcra.reproduction.prepare_gate import TASKS


COMPARATOR_FITS_DIR = OUTPUT_ROOT / "comparator_fits"
TITLES = dict(zip(TASKS, ("Gas NOX", "Gas CO", "Mining Flotation", "TEP XMEAS(38)", "TEP XMEAS(34)")))
ABLAT = ("DCRA w/o Hazard", "DCRA w/o Traj.", "DCRA w/o Lev.", "DCRA", "DCRA-SG", "DCRA-Fixed")
LEGACY = ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_JITL", "TAFAS", "Proceed", "Delayed_RLS")
TRANSFER_ORDER = ("GRU", "1D-TCN", "iTransformer", "LightGBM")
FIELDS = ("rmse", "mae", "r2", "worst_10pct_rmse", "ntr")


def read(filename, folder=RESULTS):
    return json.loads((folder / filename).read_text(encoding="utf-8"))


def index(rows, dims):
    result = {tuple(r[k] for k in dims): r for r in rows}
    if len(result) != len(rows) or not all(isfinite(r[k]) for r in rows for k in FIELDS):
        raise ValueError(f"Duplicate or nonfinite results indexed by {dims}")
    return result


def ranking(table, methods, delays, final):
    result = []
    for method in methods:
        scores, post = [], []
        w = t = l = 0
        for k, taus in delays.items():
            task, posts = [], []
            for tau in taus:
                row, frozen, chosen = (table[k, tau, m] for m in (method, "Frozen_GRU", final))
                task.append((row["rmse"] / frozen["rmse"], row["worst_10pct_rmse"] / frozen["worst_10pct_rmse"],
                             row["ntr"], row["latency_ms_per_step"]))
                if k.startswith("tep"):
                    posts.append(row["post_switch_rmse"] / frozen["post_switch_rmse"])
                gap = row["rmse"] - chosen["rmse"]
                tolerance = max(1e-10, 1e-7 * frozen["rmse"])
                w += gap > tolerance
                t += abs(gap) <= tolerance
                l += gap < -tolerance
            scores.append(list(map(mean, zip(*task))))
            if posts:
                post.append(mean(posts))
        result.append({"method": method, **dict(zip(("rmse_over_frozen", "worst_over_frozen", "ntr", "ms_per_step"),
                                                   map(mean, zip(*scores)))),
                       "tep_post_over_frozen": mean(post), "final_wins": w, "final_ties": t, "final_losses": l})
    return result


def average_transfer(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["task"], r["backbone"], r["method"]), []).append(r)
    return [{"task": task, "backbone": b, "method": m, "delays": sorted(r["tau"] for r in matches),
             **{metric: mean(r[metric] for r in matches) for metric in FIELDS}}
            for (task, b, m), matches in grouped.items()]


def average_noise(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["task"], r["tau"], r["method"], r["noise_fraction"]), []).append(r)
    summary = []
    for (task, tau, method, level), matches in grouped.items():
        n = 1 if level == 0. else len(SEEDS)
        if len(matches) != n or (level and {r["seed"] for r in matches} != set(SEEDS)):
            raise RuntimeError("Unexpected noise replication count")
        clean = grouped[task, tau, method, 0.][0]["rmse"]
        rmse = [r["rmse"] for r in matches]
        if method == "Frozen_GRU" and any(not isclose(v, clean, rel_tol=1e-12) for v in rmse):
            raise RuntimeError("Noise affected the frozen model or the score target")
        summary.append({"task": task, "tau": tau, "method": method, "noise_fraction": level, "replicates": n,
                        "noise_sigma": matches[0]["noise_sigma"], "test_target_std": matches[0]["test_target_std"],
                        **{key: mean(r[key] for r in matches) for key in FIELDS},
                        "rmse_sd": stdev(rmse) if n > 1 else 0.,
                        "rmse_relative_change": mean(rmse) / clean - 1.})
    return summary


def transfer_methods(backbone, final):
    return ("Frozen_Backbone", "EWMA_Bias", "Delayed_JITL" if backbone == "LightGBM" else "Delayed_OFT",
            "Delayed_RLS", "DCRA w/o Hazard", final)


def noise_methods(final):
    return ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_JITL", "Delayed_RLS", "DCRA w/o Hazard", final)


def summary_table(rows, final):
    lines = ["| Method | RMSE / Frozen | Worst-10% / Frozen | NTR | TEP Post-Switch / Frozen | ms/step | Final wins / ties / losses |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        wins = f"{r['final_wins']} / {r['final_ties']} / {r['final_losses']}" if r["method"] != final else "—"
        lines.append(f"| {r['method']} | {r['rmse_over_frozen']:.3%} | {r['worst_over_frozen']:.2%} | {r['ntr']:.2%} | "
                     f"{r['tep_post_over_frozen']:.2%} | {r['ms_per_step']:.3f} | {wins} |")
    return lines


def markdown(final, selection, ablation, sota, settings, transfer, noisy, table, delays):
    pooled = selection["normalized_validation_mse"]
    lines = ["# benchmark · Final five-expert DCRA-6B", "",
             f"The validation-locked method is **{final}**. The equally weighted validation MSE/Frozen is "
             f"{pooled['DCRA']:.4%} for DCRA and {pooled['DCRA-SG']:.4%} for DCRA-SG.", "",
             "benchmark preserves predict, score, then release ordering for labels due at the same timestamp. When Mining "
             "has missing hours, labels already overdue are released before the next prediction. SG uses the most recent "
             "observable trajectory hazard for those labels.", "",
             "## A · Five-expert ablation", "", *summary_table(ablation, final), "",
             "| Task | η | κ_lev | κ_traj | SOLID Adam LR | ADAPT-Z Adam LR |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, setting in settings.items():
        p = setting["parameters"]
        lines.append(f"| {TITLES[key]} | {p['eta']:g} | {p['kappa_lev']:g} | {p['kappa_traj']:g} | "
                     f"{setting['SOLID_Tuned']['lr']:g} | {setting['ADAPT_Z_Online']['lr']:g} |")
    lines.extend(("", "All five-expert methods use γ=0.97 and δ₀=0.75. All calibrated variants inherit the same η. "
                  "Universal uses η=6, κ_lev=0.35 and κ_traj=0.45 across all tasks.", "",
                  "## B · Updated twelve-method leaderboard", "", *summary_table(sota, final), "",
                  "Each task weights its delays equally, and the five tasks are then weighted equally. TEP Post-Switch "
                  "uses both TEP tasks. New latency values come from independent runs over the first 1,536 test steps. "
                  "The seven reused comparator fits methods retain their historical timing protocols.", "",
                  "SOLID uses 32 retrieved, released examples, a freshly reset head and ten clipped Adam updates. "
                  "Online ADAPT-Z initializes from the comparator fits OOF adapter and takes one clipped Adam step on each "
                  "released observation using the feature vector saved at prediction. The common GRU head remains frozen.", "",
                  "## C · Cross-backbone transfer", "",
                  "Each cell shows mean RMSE / Worst-10% RMSE / NTR within the corresponding task and backbone. "
                  "LightGBM uses JITL in the head-adaptation column. Its RLS features are standardized current values "
                  "and window means (18 Gas features, 66 TEP features). The tree additionally sees window standard "
                  "deviations and first-to-last changes. The three Hedge scalars transfer from the task's GRU settings.", "",
                  "| Task | Backbone | Frozen | EWMA | OFT / JITL | RLS | Online5 | Final |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"))
    transfer_idx = {(r["task"], r["backbone"], r["method"]): r for r in transfer}
    for key in ("gas_nox", "gas_co", "tep_selected"):
        precision = 5 if key.startswith("tep") else 3
        for b in TRANSFER_ORDER:
            values = [transfer_idx[key, b, m] for m in transfer_methods(b, final)]
            cells = [f"{v['rmse']:.{precision}f} / {v['worst_10pct_rmse']:.{precision}f} / {v['ntr']:.1%}" for v in values]
            lines.append(f"| {TITLES[key]} | {b} | " + " | ".join(cells) + " |")
    lines.extend(("", "## D · Laboratory assay noise", "",
                  "The score target stays clean. Each noisy entry gives mean RMSE ± sample SD across five paired seeds. "
                  "Parentheses give the change from that method's clean RMSE. The configured Gaussian scale is a "
                  "fraction of the clean test target's standard deviation and is used only by the noise injector.", ""))
    noise_idx = {(r["task"], r["tau"], r["method"], r["noise_fraction"]): r for r in noisy}
    for key, taus in DELAYS.items():
        precision = 6 if key.startswith("tep") else 4
        for tau in taus:
            lines.extend((f"### {TITLES[key]}, τ={tau}", "", "| Method | Clean RMSE | 5% noise | 10% noise |",
                          "|---|---:|---:|---:|"))
            for method in noise_methods(final):
                clean, five, ten = (noise_idx[key, tau, method, l] for l in (0., *LEVELS))
                fmt = lambda r: f"{r['rmse']:.{precision}f} ± {r['rmse_sd']:.{precision}f} ({r['rmse_relative_change']:+.3%})"
                lines.append(f"| {method} | {clean['rmse']:.{precision}f} | {fmt(five)} | {fmt(ten)} |")
            lines.append("")
    methods = [r["method"] for r in sota]
    for key, taus in delays.items():
        tep = key.startswith("tep")
        precision = 6 if tep else 4
        lines.extend((f"## {TITLES[key]} · per-delay main metrics", "",
                      "Cells report RMSE / MAE / R² / Worst-10% RMSE / NTR / ms per step"
                      + (" / Post-Switch RMSE." if tep else "."), "",
                      "| Method | " + " | ".join(f"τ={t}" for t in taus) + " |", "|---|" + "---:|" * len(taus)))
        for method in methods:
            cells = []
            for tau in taus:
                r = table[key, tau, method]
                x = (f"{r['rmse']:.{precision}f} / {r['mae']:.{precision}f} / {r['r2']:.4f} / "
                     f"{r['worst_10pct_rmse']:.{precision}f} / {r['ntr']:.1%} / {r['latency_ms_per_step']:.3f}")
                cells.append(x + (f" / {r['post_switch_rmse']:.{precision}f}" if tep else ""))
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    (RESULTS / "benchmark_tables.md").write_text("\n".join(lines), encoding="utf-8")




def report(gru_only=False):
    old = read("comparator_fits_summary.json", COMPARATOR_FITS_DIR)
    selection = read("locked_method.json")
    final = selection["method"]
    deltas = {k: old["settings"][k]["delays"] for k in TASKS}
    settings = {k: read(f"calibrated_{k}.json") for k in TASKS}
    new_gru = [r for k, taus in deltas.items() for tau in taus for r in read(f"gru_{k}_{tau}.json")["rows"]]
    rows_gru = [r for r in new_gru if r["method"] != "Frozen_GRU"]
    historical = [dict(r, backbone="GRU") for r in old["metrics"] if r["method"] in LEGACY]
    table = index([*historical, *rows_gru], ("task", "tau", "method"))
    if len(new_gru) != 216 or len(table) != 360:
        raise RuntimeError("Incomplete benchmark GRU runs")
    for r in new_gru:
        if r["method"] == "Frozen_GRU" and not isclose(r["rmse"], table[r["task"], r["tau"], "Frozen_GRU"]["rmse"], rel_tol=1e-5):
            raise RuntimeError("GRU frozen baseline verification failed")
    ablation_rows = [r for r in rows_gru if r["method"] in ABLAT]
    ablation = ranking(table, ABLAT, deltas, final)
    sota_methods = (*LEGACY, "SOLID_Tuned", "ADAPT_Z_Online", "DCRA w/o Hazard", "DCRA-Fixed", final)
    sota = sorted(ranking(table, sota_methods, deltas, final), key=lambda row: row["rmse_over_frozen"])
    sota_rows = [r for r in table.values() if r["method"] in sota_methods]
    if gru_only:
        write_csv(RESULTS / "benchmark_sota.csv", sota)
        write_csv(RESULTS / "benchmark_ablation.csv", ablation)
        complete = [dict(row, experiment=kind) for kind, rows in
                    (("sota", sota_rows), ("ablation", ablation_rows)) for row in rows]
        # Keep complete transfer and robustness results on a repeated RQ1 run.
        summary_path = RESULTS / "benchmark_summary.json"
        if not summary_path.is_file() or "transfer" not in read(summary_path.name):
            write_csv(RESULTS / "benchmark_summary.csv", complete)
            save_json(summary_path, {"locked_method": selection, "settings": settings,
                      "ablation": ablation, "leaderboard": sota, "ablation_rows": ablation_rows,
                      "leaderboard_rows": sota_rows})
        return
    transfer = [dict(table[k, tau, m], method="Frozen_Backbone" if m == "Frozen_GRU" else m)
                for k in TRANSFER_TASKS for tau in deltas[k] for m in
                ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_RLS", "DCRA w/o Hazard", final)]
    transfer_setup = {}
    for b in BACKBONES:
        for k in TRANSFER_TASKS:
            prefix = name(k, b)
            result = read(f"transfer_{prefix}.json")
            transfer.extend(result["rows"])
            transfer_setup[prefix] = {"fit": read(f"{prefix}_fit.json"), "calibration": result["baselines"],
                                      "bh_seed": result["bh_seed"]}
    assert len(index(transfer, ("task", "backbone", "tau", "method"))) == 360
    transfer_mean = average_transfer(transfer)
    noise, draws = [], {}
    for k, taus in DELAYS.items():
        for tau in taus:
            for s in SEEDS:
                r = read(f"noise_{k}_{tau}_{s}.json")
                noise.extend(r["rows"])
                draws[f"{k}/{tau}/{s}"] = {a: r[a] for a in ("draw_std", "draw_mean")}
    assert len(index(noise, ("task", "tau", "method", "noise_fraction", "seed"))) == 308
    assert len(sota_rows) == 288 and len(ablation_rows) == 144
    for r in noise:
        if r["noise_fraction"] == 0. and not isclose(r["rmse"], table[r["task"], r["tau"], r["method"]]["rmse"], rel_tol=.01):
            raise RuntimeError(f"Clean comparison failed for {r['method']} {r['task']}/{r['tau']}")
    noise_mean = average_noise(noise)
    summary = {
        "locked_method": selection, "settings": settings, "ablation": ablation, "leaderboard": sota,
        "ablation_rows": ablation_rows, "leaderboard_rows": sota_rows, "transfer": transfer_mean,
        "transfer_rows": transfer, "transfer_settings": transfer_setup,
        "noise": noise_mean, "noise_rows": noise, "noise_draws": draws,
        "protocol": {"selection": "Choose SG or plain before testing with equal task and delay weights on normalized validation MSE.",
                     "transfer": "Use existing splits and windows. Copy GRU Hedge coefficients and initialize moments from the new backbone's validation prefix.",
                     "noise": "Use five paired Gaussian draws per task, shared across methods, levels and delays. Training, validation, and scored labels are clean.",
                     "logging": "SOLID uses ten Adam steps. ADAPT-Z online trains the adapter from issued features, with a frozen GRU head.",
                     "timing": "Time the first 1536 steps separately for each new GRU method. Prior methods preserve comparator fits values."},
    }
    for filename, rows in (("benchmark_ablation", ablation), ("benchmark_sota", sota), ("benchmark_backbones", transfer_mean),
                           ("benchmark_noise", noise_mean), ("benchmark_noise_seeds", noise)):
        write_csv(RESULTS / f"{filename}.csv", rows)
    complete = [dict(r, experiment=label) for label, group in
                (("sota", sota_rows), ("ablation", ablation_rows), ("transfer", transfer), ("noise", noise)) for r in group]
    write_csv(RESULTS / "benchmark_summary.csv", complete)
    save_json(RESULTS / "benchmark_summary.json", summary)
    markdown(final, selection, ablation, sota, settings, transfer_mean, noise_mean, table, deltas)
    print(f"benchmark complete: {len(ablation_rows)} ablation, {len(sota_rows)} SOTA, {len(transfer)} transfer, and {len(noise)} noise rows.",
          flush=True)
