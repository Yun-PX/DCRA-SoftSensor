"""Four parameter-fixed causal residual bases for TrajGate-MS."""

from time import perf_counter_ns

import numpy as np

from dcra.methods.baselines.ridge import DelayedRidge


DEFAULTS = {"beta": 0.35, "rms_beta": 0.02, "anchor_k": 48, "kernel_width": 0.25, "anchor_age_penalty": 0.1,
            "fast_forgetting": 0.975, "fast_ridge": 2.0, "slow_forgetting": 0.9985, "slow_ridge": 25.0,
            "intercept_ratio": 0.05}
TIMING_PARTS = ("loc", "anchor", "fast", "slow", "lever_fast", "lever_slow")


class MultiScaleBases:
    def __init__(self):
        self.loc = 0.0
        self.squared_rms = 0.0
        self.fast = DelayedRidge(DEFAULTS["fast_forgetting"], DEFAULTS["fast_ridge"], intercept_ratio=DEFAULTS["intercept_ratio"])
        self.slow = DelayedRidge(DEFAULTS["slow_forgetting"], DEFAULTS["slow_ridge"], intercept_ratio=DEFAULTS["intercept_ratio"])
        self.anchor_h = np.empty((DEFAULTS["anchor_k"], 64), dtype=np.float64)
        self.anchor_e = np.empty(DEFAULTS["anchor_k"], dtype=np.float64)
        self.anchor_clock = np.empty(DEFAULTS["anchor_k"], dtype=np.int64)
        self.arrivals = 0
        self.elapsed = dict.fromkeys(TIMING_PARTS, 0)

    def anchor(self, normalized, clock):
        size = min(self.arrivals, len(self.anchor_e))
        if size == 0:
            return 0.0, 2.0
        delta = self.anchor_h[:size] - normalized
        distance = np.einsum("ij,ij->i", delta, delta)
        lag = clock - self.anchor_clock[:size]
        if np.any(lag <= 0):
            raise RuntimeError("Anchor timestamps must precede prediction")
        logits = -distance / (2 * DEFAULTS["kernel_width"] ** 2) - DEFAULTS["anchor_age_penalty"] * np.log1p(lag)
        weights = np.exp(logits - logits.max())
        return float((weights @ self.anchor_e[:size]) / weights.sum()), float(np.sqrt(distance.min()))

    def predict(self, h_aug, normalized, clock):
        start = perf_counter_ns()
        loc = self.loc
        rms = np.sqrt(self.squared_rms)
        loc_end = perf_counter_ns()
        anchor, distance = self.anchor(normalized, clock)
        anchor_end = perf_counter_ns()
        fast = h_aug @ self.fast.w
        fast_end = perf_counter_ns()
        slow = h_aug @ self.slow.w
        slow_end = perf_counter_ns()
        lever_fast = self.fast.leverage(h_aug)
        lever_fast_end = perf_counter_ns()
        lever_slow = self.slow.leverage(h_aug)
        self.elapsed["loc"] += loc_end - start
        self.elapsed["anchor"] += anchor_end - loc_end
        self.elapsed["fast"] += fast_end - anchor_end
        self.elapsed["slow"] += slow_end - fast_end
        self.elapsed["lever_fast"] += lever_fast_end - slow_end
        self.elapsed["lever_slow"] += perf_counter_ns() - lever_fast_end
        return np.array([0.0, loc, anchor, fast, slow]), distance, lever_fast, lever_slow, rms

    def update(self, h_aug, normalized, error, clock):
        start = perf_counter_ns()
        self.loc += DEFAULTS["beta"] * (error - self.loc)
        self.squared_rms += DEFAULTS["rms_beta"] * (error ** 2 - self.squared_rms)
        loc_end = perf_counter_ns()
        slot = self.arrivals % len(self.anchor_e)
        self.anchor_h[slot] = normalized
        self.anchor_e[slot] = error
        self.anchor_clock[slot] = clock
        self.arrivals += 1
        anchor_end = perf_counter_ns()
        self.fast.update(h_aug, error)
        fast_end = perf_counter_ns()
        self.slow.update(h_aug, error)
        self.elapsed["loc"] += loc_end - start
        self.elapsed["anchor"] += anchor_end - loc_end
        self.elapsed["fast"] += fast_end - anchor_end
        self.elapsed["slow"] += perf_counter_ns() - fast_end
