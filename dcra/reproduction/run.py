"""Run independent portions of the paper benchmark with resumable workers."""
import argparse
from pathlib import Path
import subprocess
import sys

from dcra.paths import CHECKPOINTS, RESULTS, ROOT
from dcra.reproduction.prepare_gate import TASKS, schedule

INTERNAL = ROOT / "dcra/reproduction"
BENCHMARK = RESULTS / "benchmark"


def module(name, *arguments):
    subprocess.run([sys.executable, "-m", f"dcra.reproduction.{name}", *arguments],
                   cwd=ROOT, check=True)


def training(gpus):
    module("gas_baselines", "--resume", "--gpu-ids", *gpus)
    module("mining_tep_baselines", "--gpu-ids", *gpus)
    folder = RESULTS / "initial_fits"
    folder.mkdir(parents=True, exist_ok=True)
    schedule([(["--worker", "oof", "--target", target], f"oof_{target.lower()}")
              for target in ("NOX", "CO") if not (folder / f"oof_{target.lower()}.npz").is_file()],
             gpus, INTERNAL / "gas_diagnostics.py", output_dir=folder)
    module("prepare_folds", "--gpu-ids", *gpus)
    module("transfer", "--fit-only", "--gpu-ids", *gpus)


def diagnostics(gpus):
    for job in ("gas_diagnostics", "matched_diagnostics", "gate_diagnostics", "hedge_diagnostics"):
        module(job, "--gpu-ids", *gpus)
    module("fit_comparators", "--gpu-ids", *gpus)


def sota(gpus):
    from dcra.data.preprocess import task_for
    from dcra.reproduction.benchmark_worker import lock_method
    from dcra.reproduction.report import report

    diagnostics(gpus)
    BENCHMARK.mkdir(parents=True, exist_ok=True)
    worker = INTERNAL / "benchmark_worker.py"
    tune = [(["calibrate", key], f"calibrated_{key}") for key in TASKS
            if not (BENCHMARK / f"calibrated_{key}.json").is_file()]
    schedule(tune, gpus, worker, output_dir=BENCHMARK)
    if tune or not (BENCHMARK / "locked_method.json").is_file():
        lock_method()
    schedule([(["evaluate", key, str(delay)], f"gru_{key}_{delay}") for key in TASKS
              for delay in task_for(key).delays if not (BENCHMARK / f"gru_{key}_{delay}.json").is_file()],
             gpus, worker, output_dir=BENCHMARK)
    report(gru_only=True)


def analysis(mode, device):
    module("analysis", "--section", mode, "--device", device)


def robustness(gpus, device):
    from dcra.reproduction.report import report

    module("noise", "--gpu-ids", *gpus)
    report()
    analysis("statistics", device)


def main(experiment):
    parser = argparse.ArgumentParser(description=f"Reproduce {experiment} in the DCRA benchmark.")
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda:0", help="Encoder device for analysis commands")
    args = parser.parse_args()
    for phase in ("gas_baselines", "initial_fits", "residual_folds", "trajectory_gate",
                  "trajectory_hedge", "comparator_fits", "benchmark"):
        (CHECKPOINTS / phase).mkdir(parents=True, exist_ok=True)
    gpus = list(map(str, args.gpu_ids))
    if experiment == "backbone training":
        training(gpus)
    elif experiment == "RQ1":
        sota(gpus)
    elif experiment == "RQ2":
        analysis("replays", args.device)
    elif experiment == "RQ3":
        analysis("replays", args.device)
        analysis("drift", args.device)
    elif experiment == "RQ4":
        module("transfer", "--gpu-ids", *gpus)
    elif experiment == "RQ5":
        robustness(gpus, args.device)
    elif experiment == "Appendix C.2":
        diagnostics(gpus)

