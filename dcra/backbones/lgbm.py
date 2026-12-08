"""LightGBM features for the frozen tree-backbone experiment."""
import numpy as np


def window_summary(windows):
    return np.concatenate((windows[:, -1], windows.mean(1), windows.std(1),
                           windows[:, -1] - windows[:, 0]), axis=1)

