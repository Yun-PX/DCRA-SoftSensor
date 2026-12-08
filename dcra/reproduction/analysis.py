"""Export causal benchmark replay diagnostics and statistical tests without fitting backbones."""

import argparse
import csv
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from dcra.evaluation.stats import sota_fingerprint, statistical_tests

import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.evaluation.results import BLOCKS, FINAL, FROZEN, GROUPS, METHODS, TASKS, load_json, load_rows, sota_index

RESULTS = OUTPUT_ROOT
OUT = RESULTS / "paper_assets/data"
GAS = DATA / "raw/gas_turbine"
TAIL = {"gas_nox": 24, "gas_co": 24, "mining": 6, "tep_selected": 16}
SENSITIVITY = ("gas_nox", "gas_co", "tep_selected")
TAIL_METHODS = (FROZEN, "EWMA_Bias", "Delayed_OFT", "ADAPT_Z_Online", "Delayed_RLS", FINAL)
TRACE_METHODS = (FINAL, "DCRA w/o Hazard", "Delayed_RLS", "Delayed_OFT", FROZEN)
SCORE_WINDOW = 200
SOURCE = RESULTS / "benchmark/benchmark_summary.csv"


def write_json(path, data):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_npz(path, **data):
    arrays = {k: np.asarray(v) for k, v in data.items()}
    if any(x.dtype.hasobject for x in arrays.values()):
        raise TypeError(f"Object arrays are not supported in {path.name}")
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)






def load_stream(key, gas_dir, device):
    import torch
    from dcra.reproduction.comparator_worker import embed, head_arrays
    from dcra.data.gas_turbine import load_gas_turbine
    from dcra.data.preprocess import task_for, test_data
    from dcra.backbones.gru import load_base

    task = task_for(key)
    if not task.checkpoint.is_file():
        raise FileNotFoundError(f"benchmark frozen checkpoint required: {task.checkpoint}")
    if key.startswith("gas_"):
        dataset = load_gas_turbine(gas_dir, task.target)
        test, scaler, bridge, clock, switch = dataset.test, dataset.y_scaler, dataset.test.x_raw, None, None
    else:
        test, scaler, bridge, clock, switch = test_data(task)
    model, _ = load_base(task.checkpoint, task.target, device)
    torch.set_num_threads(1)
    with torch.inference_mode():
        hidden, base = embed(model, torch.from_numpy(test.sequences).to(device))
    head, _ = head_arrays(model)
    return task, test, scaler, bridge, clock, switch, hidden, base, model, head


def rolling(values, window=SCORE_WINDOW):
    """Trailing means, aligned to the window's right edge, with no imputed warm-up."""
    cumsum = np.concatenate((np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0, dtype=np.float64)))
    return (cumsum[window:] - cumsum[:-window]) / window


def gas_calendar():
    from dcra.data.gas_turbine import ANNUAL_ROWS

    years = np.repeat(list(ANNUAL_ROWS), list(ANNUAL_ROWS.values()))
    within = np.concatenate([np.arange(n) for n in ANNUAL_ROWS.values()])
    progress = np.concatenate([np.arange(n) / n for n in ANNUAL_ROWS.values()])
    return years, within, progress


def verify_replay(table, task, tau, predictions, y):
    audit = {}
    for method, prediction in predictions.items():
        observed = float(np.sqrt(np.mean((prediction - y) ** 2)))
        locked = table[task, tau, method]["rmse"]
        abs_error = abs(observed - locked)
        # benchmark adapters and the inherited baselines use different GPU kernels.
        relative_error = abs_error / locked
        if not np.isfinite(observed) or relative_error > 1e-4:
            raise ValueError(f"Replay RMSE differs for {task}/{tau}/{method}: {observed} vs {locked}")
        audit[method] = {"replay_rmse": observed, "locked_rmse": locked, "absolute_delta": abs_error,
                         "relative_delta": relative_error}
    return audit


def legacy_predictions(key, tau, table, stream):
    import torch
    from dcra.reproduction.benchmark_worker import baseline_paths, predict_paths
    from dcra.methods import dcra as bh
    from dcra.methods.baselines.classical import BiasCorrection, DelayedOFT
    from dcra.data.stream import evaluate_stream

    _, test, scaler, _, clock, _, hidden, base, model, _ = stream
    error = test.y_scaled.astype(np.float64) - base
    _, before, _ = bh.due_limits(len(base), tau, clock)
    beta = float(table[key, tau, "EWMA_Bias"]["selected_beta"])
    lr = float(table[key, tau, "Delayed_OFT"]["selected_lr"])
    setting = table[key, tau, "Delayed_RLS"]
    rls = (float(setting["rls_forgetting"]), float(setting["rls_ridge"]))
    paths = baseline_paths(hidden, error, beta, lr if key == "tep_selected" else None, rls)
    predictions = predict_paths(hidden, base, before, paths)
    if key != "tep_selected":
        # These leaderboard rows inherit the original eager gas baselines/1 Adam protocol.
        device = next(model.parameters()).device
        embeddings = torch.from_numpy(hidden).to(device)
        inputs = torch.from_numpy(test.sequences).to(device)
        for name, predictor in (("EWMA_Bias", BiasCorrection(model, beta, base)),
                                ("Delayed_OFT", DelayedOFT(model, lr, embeddings))):
            raw, _, _ = evaluate_stream(predictor, inputs, test.y_raw, test.y_scaled, tau=tau, y_scaler=scaler, clock=clock)
            predictions[name] = (raw - scaler.mean_[0]) / scaler.scale_[0]
    return predictions


def risk_path(error, expert, before, discount):
    # Ordinary DCRA never gates the expert updates. Changing the risk discount
    # can therefore reuse the original issued experts and the same release clock.
    risk = np.zeros(expert.shape[1])
    history = np.zeros((len(error) + 1, expert.shape[1]))
    sigma2 = 0.
    for i, (residual, issued) in enumerate(zip(error, expert)):
        sigma2 = discount * sigma2 + (1. - discount) * residual ** 2 if i else residual ** 2
        risk *= discount
        risk += (1. - discount) * (residual - issued) ** 2 / (sigma2 + 1e-8)
        history[i + 1] = risk
    return history[before]


def traces(stream, normalized_bridge, tau, seed):
    from dcra.methods import dcra as bh
    from dcra.methods._six_experts import Moments

    _, test, _, _, clock, _, hidden, base, *_ = stream
    error = test.y_scaled.astype(np.float64) - base
    n = len(error)
    issued, risk, raw, calibrated_hazard = (np.empty((n, width)) for width in (5, 5, 4, 4))

    def capture(t, baseline, experts, risks, values, hazard):
        issued[t], risk[t], raw[t], calibrated_hazard[t] = experts, risks, values, hazard

    bh.replay(lambda t: (hidden[t], base[t]), normalized_bridge, lambda t, b: error[t], tau, hidden.shape[1],
              consume=capture, clock=clock, seed=seed)
    moments = Moments(seed)
    z = np.asarray([moments.observe(row) for row in raw])
    _, before, _ = bh.due_limits(n, tau, clock)
    if not np.array_equal(bh.excess(z, bh.DELTA), calibrated_hazard):
        raise ValueError("Hazard replay disagrees with the original benchmark implementation")
    if not np.array_equal(risk_path(error, issued, before, bh.GAMMA), risk):
        raise ValueError("Risk replay disagrees with the original benchmark implementation")
    return issued, risk, calibrated_hazard, z, before


def sensitivity_grid(gamma, delta):
    values = (0., .15, .25, .4, .6, 1., 1.5)
    for klev, ktraj in product(values, repeat=2):
        yield "kappa_grid", {"kappa_lev": klev, "kappa_traj": ktraj}, gamma, delta
    for v in (.94, .96, .97, .98, .99):
        yield "gamma_risk", {}, v, delta
    for v in (2, 4, 6, 8, 12, 16):
        yield "eta", {"eta": v}, gamma, delta
    for v in (.5, .75, 1., 1.25):
        yield "delta_0", {}, gamma, v


def sweep(stream, tau, trace, params, table):
    from dcra.methods import dcra as bh
    from dcra.data.stream import summarize

    task, test, scaler, _, _, _, _, base, *_ = stream
    issued, risk, hazard, z, before = trace
    y = test.y_raw
    frozen = base * scaler.scale_[0] + scaler.mean_[0]
    _, frozen_windows = summarize(y, frozen, (frozen - y) ** 2, None)
    frozen_locked = table[task.key, tau, FROZEN]
    error = test.y_scaled.astype(np.float64) - base
    risks = {g: risk if g == bh.GAMMA else risk_path(error, issued, before, g) for g in (.94, .96, .97, .98, .99)}
    hazards = {d: hazard if d == bh.DELTA else bh.excess(z, d) for d in (.5, .75, 1., 1.25)}
    output = []
    for sweep_name, override, gamma, delta in sensitivity_grid(bh.GAMMA, bh.DELTA):
        selected = replace(params, **override)
        predicted = (base + bh.mix(issued, risks[gamma], hazards[delta], tau, selected)[0]) * scaler.scale_[0] + scaler.mean_[0]
        metrics, _ = summarize(y, predicted, (predicted - y) ** 2, None, frozen_windows)
        output.append((metrics["rmse"] / frozen_locked["rmse"],
                       metrics["worst_10pct_rmse"] / frozen_locked["worst_10pct_rmse"], metrics["ntr"]))
    return output


def adapt_predictions(stream, tau, settings):
    import torch
    from dcra.methods.baselines import otsf_tta as sota
    from dcra.methods.baselines import _online_adapters as v2

    task, test, _, _, clock, _, hidden, base, _, head = stream
    adapter = sota.OffsetNetwork("ADAPT_Z").eval()
    path = CHECKPOINTS / f"comparator_fits/ADAPT_Z_{task.key}.pt"
    adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    _, values = v2.adapt_replay(adapter, lambda t: (hidden[t], base[t]), test.y_scaled.astype(np.float64),
                               tau, clock, head, (settings["ADAPT_Z_Online"]["lr"],))
    return values[:, 0]


def register_case(key, tau, stream, predictions, weights, online_weights, hazards, output):
    _, test, scaler, _, _, switch, _, base, *_ = stream
    prediction = np.column_stack([predictions[m] for m in TRACE_METHODS])
    if key == "tep_selected":
        from dcra.data.preprocess import cut_points, tep_observations

        obs = tep_observations(stream[0].target)
        start = cut_points(len(obs["y"]))[1]
        status = obs["status"][start:]
        if not np.array_equal(obs["y"][start:], test.y_raw) or not np.array_equal(obs["switch"][start:], switch):
            raise ValueError("TEP STATUS alignment differs from the locked test stream")
        output.update(tep_tau=tau, tep_test_step=np.arange(len(base)), tep_y_true=test.y_raw,
                      tep_y_base=base * scaler.scale_[0] + scaler.mean_[0], tep_y_hat=prediction,
                      tep_alpha=weights, tep_online_alpha=online_weights, tep_h_traj=hazards[:, 0], tep_h_lev_fast=hazards[:, 1],
                      tep_h_lev_med=hazards[:, 2], tep_h_lev_slow=hazards[:, 3], tep_status=status,
                      tep_switch=switch, tep_context_window=np.array([9500, 9900]),
                      tep_core_window=np.array([9660, 9820]))
        output.update({f"tep_alpha_{i}": weights[:, i] for i in range(5)})
    if key == "gas_nox":
        year, row, fraction = (a[-len(base):] for a in gas_calendar())
        if len(base) != 18118:
            raise ValueError("Unexpected Gas NOX test length")
        output.update(gas_nox_tau=tau, gas_nox_test_step=np.arange(len(base)), gas_nox_y_true=test.y_raw,
                      gas_nox_y_hat=prediction, gas_nox_year=year, gas_nox_row_in_year=row,
                      gas_nox_year_progress=fraction, gas_nox_year_position=year + fraction,
                      gas_nox_rolling_step=np.arange(SCORE_WINDOW - 1, len(base)),
                      gas_nox_rolling_rmse=np.sqrt(rolling((prediction - test.y_raw[:, None]) ** 2)),
                      gas_nox_rolling_mean_alpha=rolling(weights), gas_nox_alpha=weights,
                      gas_nox_online_rolling_mean_alpha=rolling(online_weights))


def replay_exports(gas_dir, device, table, settings, previous):
    from dcra.methods import dcra as bh

    error_arrays, case, by_task, quantiles, audit = {}, {}, {}, {}, {}
    for key, tau_tail in TAIL.items():
        stream = load_stream(key, gas_dir, device)
        _, test, scaler, bridge, _, _, _, base, *_ = stream
        params = bh.Parameters(**settings[key]["parameters"])
        normalized_bridge = (bridge - previous[key]["bridge_train_mean"]) / previous[key]["bridge_train_std"]
        delays = TASKS[key][1] if key in SENSITIVITY else (tau_tail,)
        local_sweep = []
        for tau in delays:
            seed = settings[key]["seed"][str(tau)]["normal"]
            trace = traces(stream, normalized_bridge, tau, seed)
            issued, risk, hazards, *_ = trace
            correction, weights = bh.mix(issued, risk, hazards, tau, params)
            if key in SENSITIVITY:
                local_sweep.append(sweep(stream, tau, trace, params, table))
                frozen_and_final = {FROZEN: base * scaler.scale_[0] + scaler.mean_[0],
                                    FINAL: (base + correction) * scaler.scale_[0] + scaler.mean_[0]}
                audit[f"sensitivity/{key}/{tau}"] = verify_replay(table, key, tau, frozen_and_final, test.y_raw)
            if tau == tau_tail:
                if not np.allclose(weights.sum(1), 1.) or not np.isfinite(weights).all():
                    raise ValueError(f"Invalid expert weights on {key}/{tau}")
                online = replace(params, kappa_lev=0., kappa_traj=0.)
                online_correction, online_weights = bh.mix(issued, risk, hazards, tau, online)
                predictions = {FROZEN: base, FINAL: base + correction,
                               "DCRA w/o Hazard": base + online_correction,
                               **legacy_predictions(key, tau, table, stream),
                               "ADAPT_Z_Online": adapt_predictions(stream, tau, settings[key])}
                physical = {m: v * scaler.scale_[0] + scaler.mean_[0] for m, v in predictions.items()}
                prefix = f"{key}__tau{tau}"
                audit[prefix] = verify_replay(table, key, tau, physical, test.y_raw)
                values = np.column_stack([np.abs(physical[m] - test.y_raw) for m in TAIL_METHODS])
                q = np.percentile(values, (90, 95, 99), axis=0).T
                error_arrays.update({f"{prefix}__abs_error": values, f"{prefix}__quantiles": q,
                                     f"{prefix}__test_step": np.arange(len(values))})
                quantiles[prefix] = {m: dict(zip(("p90", "p95", "p99"), series.tolist())) for m, series in zip(TAIL_METHODS, q)}
                if key in ("tep_selected", "gas_nox"):
                    register_case(key, tau, stream, physical, weights, online_weights, hazards, case)
            print(f"Causal replay {key} delay={tau}: {len(test.y_raw)} test steps", flush=True)
        if local_sweep:
            by_task[key] = np.mean(local_sweep, axis=0)

    write_npz(OUT / "mechanistic_traces.npz", **case, methods=TRACE_METHODS, experts=bh.EXPERTS,
              rolling_window=SCORE_WINDOW, windows_inclusive=True,
              gas_calendar_note="Annual file and observed within-year row fraction. Exact dates unavailable.")
    write_npz(OUT / "test_abs_errors_selected.npz", **error_arrays, methods=TAIL_METHODS, percentile_levels=[90, 95, 99])
    rows = []
    available = np.stack([by_task[k] for k in SENSITIVITY])
    if available.shape != (3, 64, 3) or not np.isfinite(available).all():
        raise ValueError(f"Unexpected sensitivity coverage: {available.shape}")
    for idx, (sweep_name, override, gamma, delta) in enumerate(sensitivity_grid(bh.GAMMA, bh.DELTA)):
        row = {"sweep": sweep_name, **{p: override.get(p) for p in ("eta", "kappa_lev", "kappa_traj")},
               "gamma_risk": gamma, "delta_0": delta, "tasks": len(SENSITIVITY),
               "task_delay_blocks": sum(len(TASKS[k][1]) for k in SENSITIVITY)}
        for label, values in zip(SENSITIVITY, available[:, idx]):
            row.update({f"{label}_{m}": float(v * 100) for m, v in zip(("norm_rmse_pct", "norm_worst10_pct", "ntr_pct"), values)})
            parameters = replace(bh.Parameters(**settings[label]["parameters"]), **override)
            row.update({f"{label}_{key}": val for key, val in vars(parameters).items()})
        row.update({m: float(mean(available[:, idx, i]) * 100) for i, m in enumerate(("norm_rmse_pct", "norm_worst10_pct", "ntr_pct"))})
        rows.append(row)
    temporary = OUT / "hyperparam_sensitivity.tmp.csv"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(OUT / "hyperparam_sensitivity.csv")
    return quantiles, audit


def drift_profile(gas_dir, device, table):
    import pandas as pd
    from dcra.data.gas_turbine import ANNUAL_ROWS
    from dcra.data.mining import TARGET

    data = {}
    years, within, progress = gas_calendar()
    data.update(gas_year=years, gas_row_in_year=within, gas_year_progress=progress, gas_year_position=years + progress,
                gas_rolling_window=SCORE_WINDOW, gas_target_mean_step=np.arange(SCORE_WINDOW - 1, len(years)),
                gas_calendar_note="Annual file and observed within-year row fraction. Exact dates unavailable.")
    for key in ("gas_nox", "gas_co"):
        stream = load_stream(key, gas_dir, device)
        task, test, scaler, _, _, _, _, base, *_ = stream
        raw_target = np.concatenate([pd.read_csv(gas_dir / f"gt_{year}.csv", usecols=[task.target])[task.target].to_numpy()
                                     for year in ANNUAL_ROWS])
        start = len(raw_target) - len(base)
        frozen = base * scaler.scale_[0] + scaler.mean_[0]
        verify_replay(table, key, TAIL[key], {FROZEN: frozen}, test.y_raw)
        data.update({f"{key}_y": raw_target, f"{key}_rolling_mean": rolling(raw_target),
                     f"{key}_frozen_rolling_rmse": np.sqrt(rolling((frozen - test.y_raw) ** 2)),
                     f"{key}_frozen_rolling_step": np.arange(start + SCORE_WINDOW - 1, len(years))})

    sensor = "Flotation_Column_01_Air_Flow"
    processed = DATA / "processed/mining_clean.parquet"
    frame = (pd.read_parquet(processed, columns=["date", sensor, TARGET]) if processed.is_file() else
             pd.read_csv(DATA / "raw/mining/mining_original.zip", compression="zip", decimal=",",
                         usecols=lambda name: name.strip().replace(" ", "_") in ("date", sensor, TARGET)))
    frame.columns = frame.columns.str.strip().str.replace(" ", "_", regex=False)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    groups = frame.groupby("date", sort=True)
    counts = groups.size()
    n = 72
    test_start = int(len(counts) * .55)
    hours = counts.index.to_numpy(dtype="datetime64[h]")
    start = next(i for i in range(test_start + 1, len(counts) - n + 1)
                 if np.all(counts.iloc[i:i + n].to_numpy() == 180) and
                 np.all(np.diff(hours[i - 1:i + n]) == np.timedelta64(1, "h")))
    picked = counts.index[start:start + n]
    sample = frame.loc[frame["date"].isin(picked)].sort_values("date", kind="stable").copy()
    position = sample.groupby("date").cumcount().to_numpy()
    sample_time = sample["date"].to_numpy(dtype="datetime64[s]") + position * np.timedelta64(20, "s")
    lab = groups[TARGET].last()
    lab_time = hours[start - 1:start + n] + np.timedelta64(1, "h")
    lab_values = lab.iloc[start - 1:start + n].to_numpy(dtype=float)
    visible = np.searchsorted(lab_time, sample_time, side="right") - 1
    data.update(mining_sensor_name=sensor, mining_sensor_time=sample_time, mining_sensor=sample[sensor].to_numpy(dtype=float),
                mining_lab_time=lab_time, mining_lab=lab_values, mining_lab_step_at_sensor=lab_values[visible],
                mining_sensor_period_s=20, mining_lab_period_s=3600,
                mining_time_note="20 s positions inferred from within-hour row order. Lab proxy is the last recorded value of the completed hour.")

    tep = pd.read_parquet(DATA / "raw/tep/python_data_1year.parquet", columns=["timestamp", "STATUS"])
    statuses = tep["STATUS"].to_numpy(dtype=int)
    timestamps = pd.to_datetime(tep["timestamp"], errors="raise").to_numpy(dtype="datetime64[m]")
    code, counts = np.unique(statuses, return_counts=True)
    switch = np.flatnonzero(np.diff(statuses) != 0) + 1
    if len(switch) != 285 or len(code) != 21 or not np.all(np.diff(timestamps) == np.timedelta64(3, "m")):
        raise ValueError("Unexpected TEP status or timestamp coverage")
    interval = np.diff(np.r_[timestamps[0], timestamps[switch]]).astype(np.int64)
    bins = np.arange(0, ((interval.max() // 180) + 1) * 180 + 1, 180)
    data.update(tep_status_codes=code, tep_status_counts=counts, tep_status_fractions=counts / len(statuses),
                tep_switch_steps=switch, tep_switch_time=timestamps[switch],
                tep_event_intervals_from_record_start_minutes=interval,
                tep_between_switch_intervals_minutes=interval[1:], tep_hist_edges_minutes=bins,
                tep_hist_counts_including_start=np.histogram(interval, bins=bins)[0],
                tep_hist_counts_between_switches=np.histogram(interval[1:], bins=bins)[0],
                tep_switch_interval_note="285 intervals including the partial initial segment. 284 complete intervals between consecutive switches.")
    write_npz(OUT / "dataset_drift_profile.npz", **data)
    print(f"Drift profile: {len(years)} Gas rows, {len(sample)} Mining samples, {len(switch)} TEP switches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "statistics", "replays", "drift"), default="all")
    parser.add_argument("--device", default="cuda:0", help="Torch device used solely for frozen encoder inference")
    parser.add_argument("--gas-dir", type=Path, default=GAS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    table = sota_index(load_rows("benchmark/benchmark_summary.csv"))
    digest = sota_fingerprint(table)
    benchmark = load_json("benchmark/benchmark_summary.json")
    if benchmark["locked_method"]["method"] != FINAL:
        raise ValueError("benchmark is locked to a different method")
    if args.section in ("all", "statistics"):
        stats_file = OUT / "statistical_tests_and_errors.json"
        previous = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
        if previous.get("sota_metrics_sha256") != digest:
            previous = {}
        statistical_tests(table, digest, previous.get("tail_absolute_error_quantiles"), previous.get("replay_audit"))
    if args.section in ("all", "replays"):
        settings = load_json("comparator_fits/comparator_fits_summary.json")["settings"]
        quantiles, audit = replay_exports(args.gas_dir, args.device, table, benchmark["settings"], settings)
        statistical_tests(table, digest, quantiles, audit)
    if args.section in ("all", "drift"):
        drift_profile(args.gas_dir, args.device, table)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Locked benchmark CSV changed during the export")


if __name__ == "__main__":
    main()
