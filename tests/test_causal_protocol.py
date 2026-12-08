from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dcra.methods import dcra


@pytest.mark.parametrize("clock", [None, np.array([0, 1, 4, 5, 8, 12, 13, 14])])
def test_label_access_is_delayed_and_same_clock_release_follows_scoring(clock):
    tau = 3
    time = np.arange(8) if clock is None else clock
    hidden = np.arange(16, dtype=float).reshape(8, 2) / 5
    events = []
    released = []

    def read_backbone(t):
        events.append(('predict', t))
        return hidden[t], 0.

    def read_error(i, baseline):
        events.append(('release', i))
        released.append(i)
        return float(i)

    def score(t, *unused):
        assert len(released) == np.searchsorted(time, time[t] - tau, side="left")
        events.append(('score', t))

    dcra.replay(read_backbone, hidden, read_error, tau, 2, consume=score, clock=clock)
    expected = []
    cursor = 0
    for t, now in enumerate(time):
        overdue = np.searchsorted(time, now - tau, side="left")
        due = np.searchsorted(time, now - tau, side="right")
        expected.extend(("release", i) for i in range(cursor, overdue))
        expected.extend((("predict", t), ("score", t)))
        expected.extend(("release", i) for i in range(overdue, due))
        cursor = due
    assert events == expected


def test_unreleased_labels_cannot_change_predictions():
    rng = np.random.default_rng(7)
    hidden = rng.normal(size=(200, 5))
    base = rng.normal(size=200)
    residual = rng.normal(size=200)
    modified = residual.copy()
    modified[50:] += 100
    tau = 12
    first = dcra.traces(hidden, base, residual, hidden, tau)
    second = dcra.traces(hidden, base, modified, hidden, tau)
    for original, changed in zip(first[:3], second[:3]):
        np.testing.assert_array_equal(original[:63], changed[:63])


def test_target_scale_equivariance_in_physical_units():
    rng = np.random.default_rng(17)
    hidden = rng.normal(size=(100, 4))
    scaled_base = rng.normal(size=100)
    scaled_y = .6 + scaled_base + rng.normal(scale=.2, size=100)
    tau = 7

    def adapt(y, base, shift, scale):
        normalized_base = (base - shift) / scale
        error = (y - shift) / scale - normalized_base
        issued, risk, hazard, _ = dcra.traces(hidden, normalized_base, error, hidden, tau)
        correction, _ = dcra.mix(issued, risk, hazard, tau, dcra.UNIVERSAL)
        return shift + scale * (normalized_base + correction)

    original = adapt(scaled_y, scaled_base, 0., 1.)
    rescaled = adapt(15 + 9 * scaled_y, 15 + 9 * scaled_base, 15., 9.)
    np.testing.assert_allclose(rescaled, 15 + 9 * original, atol=1e-10, rtol=0)


@pytest.mark.parametrize("use_sg", [False, True])
def test_zero_frozen_residual_preserves_backbone(use_sg):
    rng = np.random.default_rng(5)
    hidden = rng.normal(size=(120, 3))
    base = rng.normal(size=120)
    tau = 8
    issued, risk, hazard, _ = dcra.traces(hidden, base, np.zeros_like(base), hidden, tau, sg=use_sg)
    for params in dcra.variants(dcra.UNIVERSAL).values():
        correction, weights = dcra.mix(issued, risk, hazard, tau, params)
        np.testing.assert_array_equal(base + correction, base)
        np.testing.assert_allclose(weights.sum(axis=1), 1.)

