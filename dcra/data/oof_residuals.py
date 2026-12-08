"""Build rolling gas-turbine residual folds without opening any test rows."""

from pathlib import Path

from dcra.paths import DATA, CHECKPOINTS

import numpy as np
import pandas as pd
import torch

from dcra.data.gas_turbine import ANNUAL_ROWS, FEATURES
from dcra.data.sequences import chronological_sequences
from dcra.backbones.gru import load_base, train_base


def build_oof(root: Path, destination: Path, target: str, device):
    output = destination / f"oof_{target.lower()}.npz"
    if output.is_file():
        return
    raw = DATA / "raw/gas_turbine"
    limits = {2011: ANNUAL_ROWS[2011], 2012: ANNUAL_ROWS[2012], 2013: ANNUAL_ROWS[2013] // 2}
    frames = [pd.read_csv(raw / f"gt_{year}.csv", usecols=[*FEATURES, target], nrows=rows)
              for year, rows in limits.items()]
    if [len(frame) for frame in frames] != list(limits.values()):
        raise ValueError("Incomplete pre-test Gas Turbine data")
    frame = pd.concat(frames, ignore_index=True)
    x = frame.loc[:, list(FEATURES)].to_numpy(dtype=np.float64)
    y = frame[target].to_numpy(dtype=np.float64)
    year_2011 = limits[2011]
    end_2012 = year_2011 + limits[2012]

    # Epoch selection and refitting both use 2011 exclusively.
    checkpoint = (CHECKPOINTS / "initial_fits") / f"fold1_base_gru_{target.lower()}.pt"
    fit_2011 = chronological_sequences(x[:end_2012], y[:end_2012], year_2011, end_2012)
    if not checkpoint.is_file():
        inner_checkpoint = (CHECKPOINTS / "initial_fits") / f"fold1_inner_{target.lower()}.pt"
        selected = chronological_sequences(x[:year_2011], y[:year_2011], int(0.8 * year_2011), year_2011)
        train_base(selected, target, inner_checkpoint, device)
        _, info = load_base(inner_checkpoint, target, device)
        train_base(fit_2011, target, checkpoint, device, fixed_epochs=info["epoch"])
    fit_2012 = chronological_sequences(x, y, end_2012, len(y))
    fold1, _ = load_base(checkpoint, target, device)
    fold2, _ = load_base(root / f"results/gas_baselines/base_gru_{target.lower()}.pt", target, device)

    def predict(model, data):
        with torch.no_grad():
            sequences = torch.from_numpy(data.validation.sequences).to(device)
            hidden = torch.cat([model.encode(batch) for batch in sequences.split(256)])
            scaled = model.head(hidden).squeeze(-1).cpu().numpy()
        physical = scaled.astype(np.float64) * data.y_scaler.scale_[0] + data.y_scaler.mean_[0]
        return physical, hidden.cpu().numpy()

    base_2012, hidden_2012 = predict(fold1, fit_2011)
    base_2013, hidden_2013 = predict(fold2, fit_2012)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary,
                        y_true_train=y[year_2011:end_2012], y_base_train=base_2012, h_train=hidden_2012,
                        x_raw_train=x[year_2011:end_2012], y_true_validation=y[end_2012:],
                        y_base_validation=base_2013, h_validation=hidden_2013, x_raw_validation=x[end_2012:],
                        head_train=fold1.head.weight.detach().cpu().numpy().ravel() * fit_2011.y_scaler.scale_[0],
                        head_validation=fold2.head.weight.detach().cpu().numpy().ravel() * fit_2012.y_scaler.scale_[0],
                        x_scale=fit_2011.x_scaler.scale_, y_scale=fit_2011.y_scaler.scale_[0])
    temporary.replace(output)
    print(f"{target} OOF: 2012 {len(base_2012)} rows RMSE={np.sqrt(np.mean((y[year_2011:end_2012] - base_2012)**2)):.6f}; "
          f"2013 H1 {len(base_2013)} rows RMSE={np.sqrt(np.mean((y[end_2012:] - base_2013)**2)):.6f}", flush=True)
