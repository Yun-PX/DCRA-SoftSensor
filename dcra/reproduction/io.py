"""Shared GPU launch and result output for the initial fits entry points."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
RESULTS = OUTPUT_ROOT / "initial_fits"


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def gpu_worker(name):
    import torch

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Worker must see exactly one CUDA GPU")
    print(f"{name} GPU={os.environ['CUDA_VISIBLE_DEVICES']} {torch.cuda.get_device_name(0)}", flush=True)
    return torch.device("cuda:0")


def launch(script, args, name, gpu):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    log = RESULTS / f"{name}.log"
    print(f"Starting {name} on GPU {gpu}", flush=True)
    with log.open("w", encoding="utf-8") as file:
        result = subprocess.run([sys.executable, "-u", str(script), *args], cwd=ROOT, env=env,
                                stdout=file, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed on GPU {gpu}. See {log}")
    print(f"Completed {name} on GPU {gpu}", flush=True)
