"""Training and inference for the shared gas baselines GRU."""

import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 10


class BaseGRU(nn.Module):
    def __init__(self, input_dim=9):
        super().__init__()
        self.gru = nn.GRU(input_dim, 64, num_layers=2, dropout=0.1, batch_first=True)
        self.head = nn.Linear(64, 1)

    def encode(self, sequences):
        output, _ = self.gru(sequences)
        return output[:, -1, :]

    def forward(self, sequences):
        return self.head(self.encode(sequences)).squeeze(-1)


def train_base(data, target, checkpoint, device, *, fixed_epochs=None, model_factory=BaseGRU):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    input_dim = data.train.sequences.shape[-1]
    model = model_factory(input_dim).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_x = torch.from_numpy(data.train.sequences).to(device)
    train_y = torch.from_numpy(data.train.y_scaled).to(device)
    if fixed_epochs is None:
        val_x = torch.from_numpy(data.validation.sequences).to(device)
        val_y = torch.from_numpy(data.validation.y_scaled).to(device)
    best_mse = float("inf")
    best_epoch = 0
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        model.train()
        # Keep chronological order within and between training batches.
        for x, y in zip(train_x.split(BATCH_SIZE), train_y.split(BATCH_SIZE)):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
        if fixed_epochs is not None:
            continue
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([model(batch) for batch in val_x.split(BATCH_SIZE)])
            mse = F.mse_loss(predictions, val_y).item()
        print(f"{target} epoch {epoch:02d}: validation MSE={mse:.7f}", flush=True)
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({
                "target": target, "epoch": epoch, "validation_mse_scaled": mse, "input_dim": input_dim,
                "model_state_dict": model.state_dict(),
            }, temporary)
            temporary.replace(checkpoint)
        if epoch - best_epoch >= PATIENCE:
            break
    if fixed_epochs is not None:
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"target": target, "epoch": fixed_epochs, "validation_mse_scaled": None,
                    "input_dim": input_dim, "model_state_dict": model.state_dict()}, temporary)
        temporary.replace(checkpoint)
        print(f"{target}: refitted on the complete chronological training block for {fixed_epochs} epochs", flush=True)
        return
    if best_epoch == 0:
        raise RuntimeError(f"{target} did not produce a finite validation checkpoint")
    print(f"{target}: best epoch {best_epoch}, validation MSE={best_mse:.7f}", flush=True)


def load_base(checkpoint, target, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["target"] != target:
        raise ValueError(f"Checkpoint target mismatch: {saved['target']} != {target}")
    model = BaseGRU(saved.get("input_dim", 9)).to(device=device, dtype=torch.float32)
    model.load_state_dict(saved["model_state_dict"])
    model.eval().requires_grad_(False)
    return model, {key: saved[key] for key in ("epoch", "validation_mse_scaled")}
