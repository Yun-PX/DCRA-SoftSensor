"""Architecture comparisons reported in Appendix C.2."""
from functools import partial

from dcra.methods import _six_experts, _trajectory_gate, _trajectory_hedge
from dcra.methods._matched_residual import Stage2Stream
from dcra.methods._trajectory_residual import ResidualMLP, TrajProp


def replay_six_experts(*args, method, calibrated, **kwargs):
    config = _six_experts.variants(calibrated)[method]
    return _six_experts.replay(*args, configs=(config,), **kwargs)


METHODS = {
    "BlackBox_ResMLP": ResidualMLP,
    "TrajProp_Feat": partial(TrajProp, "B3", feature_space=True),
    "TrajProp_Hybrid_Matched": Stage2Stream,
    "TrajGate_MS": _trajectory_gate.replay,
    "TrajHedge_MS": _trajectory_hedge.replay,
    "DCRA-6B": partial(replay_six_experts, method="DCRA-6B"),
    "DCRA-6B w/o Anchor": partial(replay_six_experts, method="DCRA-6B w/o Anchor"),
}
