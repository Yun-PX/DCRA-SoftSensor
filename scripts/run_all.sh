#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/prepare_data.py --data-dir "${DCRA_DATA_DIR:-./data}"
for experiment in train_backbones run_sota run_ablation run_mechanism run_transfer run_robustness run_diagnostics; do
    python "scripts/$experiment.py" "$@"
done

