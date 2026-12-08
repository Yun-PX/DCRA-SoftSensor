"""TEP data aligned to measured product GC refresh points."""

import numpy as np
import pandas as pd

from dcra.data.sequences import chronological_sequences


FEATURES = tuple([f"XMEAS({i})" for i in range(1, 23)] + [f"XMV({i})" for i in range(1, 12)])
TARGETS = ("XMEAS(38)", "XMEAS(40)")


def load_tep(path, target):
    if target not in TARGETS:
        raise ValueError(f"Unknown TEP target {target}")
    frame = pd.read_parquet(path, columns=["timestamp", "STATUS", *FEATURES, *TARGETS])
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise").to_numpy()
    if len(frame) != 175200 or not (np.diff(timestamps) == np.timedelta64(3, "m")).all():
        raise ValueError("Unexpected TEP one-year length or cadence")
    expected = np.arange(5, len(frame), 5)
    for column in TARGETS:
        values = frame[column].to_numpy()
        if not np.array_equal(np.flatnonzero(np.diff(values) != 0) + 1, expected):
            raise ValueError(f"{column} is not aligned to the expected product GC phase")
    aligned = frame.iloc[::5]
    status = aligned["STATUS"].to_numpy()
    switches = np.r_[False, status[1:] != status[:-1]]
    train_stop, validation_stop = 14016, 19272
    x = aligned.loc[:, list(FEATURES)].to_numpy(dtype=np.float64)
    y = aligned[target].to_numpy(dtype=np.float64)
    data = chronological_sequences(x, y, train_stop, validation_stop, switch=switches)
    blocks = {"train": slice(0, train_stop), "validation": slice(train_stop, validation_stop),
              "test": slice(validation_stop, len(y))}
    split_info = {}
    for name, block in blocks.items():
        values = status[block]
        count = int(np.count_nonzero(np.diff(values)))
        if count < 2:
            raise ValueError(f"TEP {name} has fewer than two STATUS switches")
        split_info[name] = {"rows": len(values), "internal_status_switches": count,
                            "status_values": np.unique(values).tolist(),
                            "switch_from_previous_split": bool(switches[block.start])}
    return data, {"features": FEATURES, "gc_step_minutes": 15, "gc_start_phase": 0,
                  "splits": split_info, "train_scored_windows": len(data.train.y_raw)}
